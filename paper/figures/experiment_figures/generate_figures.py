# -*- coding: utf-8 -*-
"""Generate real experiment figures for the SP-DETR manuscript.

Run from any directory with the project virtual environment:
    python kimipaper/experiment_figures/generate_figures.py
    python kimipaper/experiment_figures/generate_figures.py --select-only

All detections, artefact boxes and scores are loaded from saved experiment
artefacts. No detector is retrained and no detection is synthesized. The PV
probability is recovered exactly from paired raw/PV-suppressed scores for the
same query box: p_art = 1 - score_pv / score_raw. Spatial heat maps are
query-level Gaussian splats for visualization, not dense backbone features.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CODE = PROJECT / "code"
OUT = HERE / "output"
DATA = HERE / "data"
EVAL = CODE / "remote_artifacts" / "eval_acm"
FPPI = CODE / "remote_artifacts" / "fppi_acm"
ATTR = CODE / "remote_artifacts" / "eval_acm"
SETS = CODE / "runs" / "ghost_evalset"

COLORS = {
    "physical": "#00E5A0", "ghost": "#FFD166", "sidelobe": "#F08CFF",
    "tp": "#00E5A0", "fp": "#FF4D4D", "host": "#4C78A8",
    "sp": "#E45756", "no_pv": "#F2CF5B", "other": "#9DA7B3",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_style() -> None:
    names = {f.name for f in fm.fontManager.ttflist}
    if "Times New Roman" not in names:
        raise RuntimeError("Times New Roman is required but was not found")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    })


def xyxy(box) -> np.ndarray:
    x, y, w, h = box[:4]
    return np.array([x, y, x + w, y + h], dtype=float)


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0)
    ix1 = np.maximum(box[0], boxes[:, 0]); iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2]); iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    a = np.clip(box[2] - box[0], 0, None) * np.clip(box[3] - box[1], 0, None)
    b = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return inter / np.clip(a + b - inter, 1e-9, None)


def load_dataset(short: str) -> dict:
    prefix = "ssdd" if short == "SSDD" else "hrs200"
    tag = "ssdd" if short == "SSDD" else "hrs"
    root = SETS / f"{prefix}_inj"
    coco = read_json(root / "_annotations.coco.json")
    images = {im["id"]: im for im in coco["images"]}
    file_to_id = {im["file_name"]: iid for iid, im in images.items()}
    gt = {iid: [] for iid in images}
    for ann in coco["annotations"]:
        gt[ann["image_id"]].append(xyxy(ann["bbox"]))
    gt = {iid: np.asarray(v, dtype=float).reshape(-1, 4) for iid, v in gt.items()}
    arts = read_json(root / "artefacts.json")["images"]
    det = {}
    for model in ("base", "acm"):
        for condition in ("clean", "inj"):
            folder = EVAL / f"{model}_{tag}_{condition}"
            raw = read_json(folder / "coco_results_test_nosuppress.json")
            sup = read_json(folder / "coco_results_test.json")
            det[model, condition, "raw"] = group_detections(raw)
            det[model, condition, "pv"] = group_detections(sup)
    return {"name": short, "root": root, "clean": SETS / f"{prefix}_clean", "inj": root,
            "images": images, "file_to_id": file_to_id, "gt": gt,
            "arts": arts, "det": det}


def group_detections(records: list) -> dict:
    out = {}
    for rec in records:
        item = dict(rec)
        item["xyxy"] = xyxy(rec["bbox"])
        out.setdefault(rec["image_id"], []).append(item)
    return out


def image_path(ds: dict, condition: str, filename: str) -> Path:
    return ds[condition] / filename


def load_image(ds: dict, condition: str, filename: str) -> np.ndarray:
    return np.asarray(Image.open(image_path(ds, condition, filename)).convert("RGB"))


def artefact_records(ds: dict, filename: str) -> list:
    rec = ds["arts"].get(filename, {"boxes": [], "kinds": [], "source": []})
    return [{"box": np.asarray(b, dtype=float), "kind": k, "source": s}
            for b, k, s in zip(rec["boxes"], rec["kinds"], rec["source"])]


def is_fired(art_box: np.ndarray, detections: list, gt: np.ndarray,
             conf: float = 0.3) -> bool:
    for d in detections:
        if d["score"] < conf or iou_one(art_box, d["xyxy"][None])[0] < 0.3:
            continue
        max_gt = iou_one(d["xyxy"], gt).max() if len(gt) else 0.0
        if max_gt < 0.5:
            return True
    return False


def recovered_queries(ds: dict, filename: str, condition: str = "inj") -> list:
    iid = ds["file_to_id"][filename]
    raw = ds["det"]["acm", condition, "raw"].get(iid, [])
    pv = ds["det"]["acm", condition, "pv"].get(iid, [])
    if len(raw) != len(pv):
        raise ValueError(f"Raw/PV query count mismatch for {filename}")
    out = []
    for r, s in zip(raw, pv):
        if not np.allclose(r["xyxy"], s["xyxy"], atol=1e-5):
            raise ValueError(f"Raw/PV query box mismatch for {filename}")
        p_art = float(np.clip(1.0 - s["score"] / max(r["score"], 1e-12), 0, 1))
        out.append({"box": r["xyxy"], "raw": float(r["score"]),
                    "pv": float(s["score"]), "p_art": p_art})
    return out


def n_fp(detections: list, gt: np.ndarray, conf: float = 0.3) -> int:
    total = 0
    for d in detections:
        if d["score"] >= conf:
            total += int(not len(gt) or iou_one(d["xyxy"], gt).max() < 0.5)
    return total


def select_cases(ds: dict) -> dict:
    detection, process = [], []
    for filename in sorted(ds["arts"]):
        iid = ds["file_to_id"][filename]
        arts = artefact_records(ds, filename)
        gt = ds["gt"][iid]
        host = ds["det"]["base", "inj", "pv"].get(iid, [])
        raw = ds["det"]["acm", "inj", "raw"].get(iid, [])
        sp = ds["det"]["acm", "inj", "pv"].get(iid, [])
        fired_host = [is_fired(a["box"], host, gt) for a in arts]
        fired_sp = [is_fired(a["box"], sp, gt) for a in arts]
        resolved = sum(a and not b for a, b in zip(fired_host, fired_sp))
        host_fp, raw_fp, pv_fp = n_fp(host, gt), n_fp(raw, gt), n_fp(sp, gt)
        fp_deltas = [r["score"] - s["score"] for r, s in zip(raw, sp)
                     if r["score"] >= 0.3 and (not len(gt) or iou_one(r["xyxy"], gt).max() < 0.5)]
        max_fp_delta = max(fp_deltas, default=0.0)
        kinds = {a["kind"] for a in arts}
        if resolved and len(arts) <= 10 and len(gt) <= 14:
            score = (20 * resolved + 2 * sum(fired_host) + 1000 * max_fp_delta
                     - 0.25 * len(arts) - 0.05 * len(gt))
            detection.append((score, filename, resolved, sum(fired_host), len(arts), len(gt),
                              host_fp, raw_fp, pv_fp, max_fp_delta))
        if "sidelobe" in kinds and any(k.startswith("ghost") for k in kinds) \
                and 2 <= len(arts) <= 6 and len(gt) <= 6:
            clean = load_image(ds, "clean", filename).astype(float)
            inj = load_image(ds, "inj", filename).astype(float)
            diff = np.abs(inj - clean).mean(axis=2)
            visibility = np.mean([diff[int(max(a["box"][1], 0)):int(min(a["box"][3], diff.shape[0])),
                                       int(max(a["box"][0], 0)):int(min(a["box"][2], diff.shape[1]))].mean()
                                  for a in arts if np.prod(np.clip(a["box"][2:] - a["box"][:2], 1, None)) > 1])
            process.append((visibility - 0.02 * len(arts), filename, len(arts), len(gt)))
    if not detection or not process:
        raise RuntimeError(f"Could not select real cases for {ds['name']}")
    detection.sort(reverse=True)
    process.sort(reverse=True)
    return {"detection": detection[0], "process": process[0],
            "detection_candidates": detection[:10], "process_candidates": process[:10]}


def draw_box(ax, box, color, lw=1.2, ls="-", zorder=5):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), max(x2 - x1, 0), max(y2 - y1, 0),
                           fill=False, edgecolor=color, linewidth=lw,
                           linestyle=ls, zorder=zorder))


def show_scene(ax, img: np.ndarray, title: str):
    ax.imshow(img)
    ax.set_title(title, pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)


def draw_artefacts(ax, arts: list, labels: bool = False):
    for a in arts:
        color = COLORS["sidelobe"] if a["kind"] == "sidelobe" else COLORS["ghost"]
        draw_box(ax, a["box"], color, 1.1, (0, (4, 2)))
        if labels:
            label = {"ghost_o1": "G1", "ghost_o2": "G2", "sidelobe": "SL"}[a["kind"]]
            x, y = a["box"][:2]
            ax.text(x, max(y - 3, 8), label, color=color, fontsize=7,
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 0.5, "edgecolor": "none"})


def draw_detections(ax, detections: list, gt: np.ndarray, conf: float = 0.3):
    for d in sorted((d for d in detections if d["score"] >= conf), key=lambda x: x["score"]):
        tp = len(gt) and iou_one(d["xyxy"], gt).max() >= 0.5
        color = COLORS["tp"] if tp else COLORS["fp"]
        draw_box(ax, d["xyxy"], color, 1.25)
        x, y = d["xyxy"][:2]
        ax.text(x, max(y - 3, 8), f'{d["score"]:.3f}', color="white", fontsize=6.2,
                bbox={"facecolor": color, "alpha": 0.75, "pad": 0.5, "edgecolor": "none"})


def save_figure(fig, stem: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=320)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def figure_process(datasets: dict, selections: dict):
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 7.2))
    exported = []
    for row, name in enumerate(("SSDD", "HRSID")):
        ds = datasets[name]
        filename = selections[name]["process"][1]
        clean = load_image(ds, "clean", filename)
        inj = load_image(ds, "inj", filename)
        iid = ds["file_to_id"][filename]
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        show_scene(axes[row, 0], clean, f"({chr(97 + row * 4)}) {name}: clean observation")
        for b in gt:
            draw_box(axes[row, 0], b, COLORS["physical"], 1.1)
        show_scene(axes[row, 1], inj, f"({chr(98 + row * 4)}) Paired artefact injection")
        draw_artefacts(axes[row, 1], arts, True)
        diff = np.abs(inj.astype(float) - clean.astype(float)).mean(axis=2)
        show_scene(axes[row, 2], inj, f"({chr(99 + row * 4)}) Absolute pixel change")
        vmax = max(float(np.percentile(diff, 99.5)), 1.0)
        im = axes[row, 2].imshow(diff, cmap="magma", vmin=0, vmax=vmax, alpha=0.82)
        cb = fig.colorbar(im, ax=axes[row, 2], fraction=0.046, pad=0.02)
        cb.ax.set_ylabel("8-bit intensity difference", rotation=90, labelpad=7)
        show_scene(axes[row, 3], inj, f"({chr(100 + row * 4)}) Role supervision targets")
        for b in gt:
            draw_box(axes[row, 3], b, COLORS["physical"], 1.2)
        draw_artefacts(axes[row, 3], arts, True)
        for a in arts:
            if 0 <= a["source"] < len(gt) and a["kind"].startswith("ghost"):
                src, dst = gt[a["source"]], a["box"]
                c1 = ((src[0] + src[2]) / 2, (src[1] + src[3]) / 2)
                c2 = ((dst[0] + dst[2]) / 2, (dst[1] + dst[3]) / 2)
                axes[row, 3].add_patch(FancyArrowPatch(c1, c2, arrowstyle="->",
                    mutation_scale=8, linewidth=0.8, linestyle=(0, (3, 2)),
                    color=COLORS["ghost"], alpha=0.85))
        exported.append({"dataset": name, "file": filename, "n_physical": len(gt),
                         "n_artefacts": len(arts), "difference_vmax_8bit": vmax})
    handles = [Line2D([0], [0], color=COLORS["physical"], lw=1.5, label="Physical ship GT"),
               Line2D([0], [0], color=COLORS["ghost"], lw=1.5, ls="--", label="Ghost role"),
               Line2D([0], [0], color=COLORS["sidelobe"], lw=1.5, ls="--", label="Sidelobe role")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.025))
    fig.suptitle("Real SAR images with controlled artefact injection and role supervision", y=1.065, fontsize=13)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save_figure(fig, "fig08_observation_role_process")
    write_json(DATA / "selected_cases.json", exported)


def query_heatmap(shape, queries: list) -> np.ndarray:
    h, w = shape[:2]
    heat = np.zeros((h, w), dtype=float)
    selected = sorted((q for q in queries if q["raw"] >= 0.05 and q["p_art"] >= 0.005),
                      key=lambda q: q["raw"], reverse=True)[:100]
    for q in selected:
        x1, y1, x2, y2 = q["box"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        sigma = float(np.clip(0.25 * np.sqrt(max((x2 - x1) * (y2 - y1), 1)), 3, 22))
        radius = int(np.ceil(3 * sigma))
        xa, xb = max(int(cx) - radius, 0), min(int(cx) + radius + 1, w)
        ya, yb = max(int(cy) - radius, 0), min(int(cy) + radius + 1, h)
        if xa >= xb or ya >= yb:
            continue
        yy, xx = np.mgrid[ya:yb, xa:xb]
        g = q["p_art"] * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        heat[ya:yb, xa:xb] = np.maximum(heat[ya:yb, xa:xb], g)
    return heat


def figure_detection(datasets: dict, selections: dict):
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 7.2))
    exported = []
    for row, name in enumerate(("SSDD", "HRSID")):
        ds = datasets[name]
        filename = selections[name]["detection"][1]
        iid = ds["file_to_id"][filename]
        img = load_image(ds, "inj", filename)
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        host = ds["det"]["base", "inj", "pv"].get(iid, [])
        raw = ds["det"]["acm", "inj", "raw"].get(iid, [])
        pv = ds["det"]["acm", "inj", "pv"].get(iid, [])
        queries = recovered_queries(ds, filename)
        panels = [(host, f"Host reference | FP={n_fp(host, gt)}"),
                  (raw, f"SP-DETR-N before PV | FP={n_fp(raw, gt)}"),
                  (None, "Recovered query artefact probability"),
                  (pv, f"SP-DETR-N after PV | FP={n_fp(pv, gt)}")]
        for col, (detections, title) in enumerate(panels):
            show_scene(axes[row, col], img, f"({chr(97 + row * 4 + col)}) {title}")
            draw_artefacts(axes[row, col], arts)
            if detections is not None:
                draw_detections(axes[row, col], detections, gt)
        heat = query_heatmap(img.shape, queries)
        masked = np.ma.masked_less(heat, 0.01)
        im = axes[row, 2].imshow(masked, cmap="turbo", vmin=0, vmax=1, alpha=0.78)
        cb = fig.colorbar(im, ax=axes[row, 2], fraction=0.046, pad=0.02)
        cb.ax.set_ylabel(r"Recovered $p_{art}$", rotation=90, labelpad=7)
        high = [q for q in queries if q["raw"] >= 0.05 and q["p_art"] >= 0.3]
        for q in sorted(high, key=lambda q: q["p_art"], reverse=True)[:12]:
            b = q["box"]
            axes[row, 2].plot((b[0] + b[2]) / 2, (b[1] + b[3]) / 2,
                              marker="+", markersize=5, markeredgewidth=0.8, color="white")
        exported.append({"dataset": name, "file": filename,
                         "host_fp": n_fp(host, gt), "sp_raw_fp": n_fp(raw, gt),
                         "sp_pv_fp": n_fp(pv, gt), "n_queries": len(queries),
                         "n_high_art_queries": len(high),
                         "max_p_art": max(q["p_art"] for q in queries)})
    handles = [Line2D([0], [0], color=COLORS["tp"], lw=1.5, label="Physical-consistent detection"),
               Line2D([0], [0], color=COLORS["fp"], lw=1.5, label="False positive"),
               Line2D([0], [0], color=COLORS["ghost"], lw=1.5, ls="--", label="Injected artefact")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.025))
    fig.suptitle("Real detections and the physical-validity suppression process (confidence = 0.3)",
                 y=1.065, fontsize=13)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save_figure(fig, "fig09_detection_pv_heatmap")
    write_json(DATA / "fig09_detection_cases.json", exported)


def summary(folder: str) -> dict:
    return read_json(FPPI / folder / "summary.json")


def parse_local_ablation() -> dict:
    path = CODE / "runs" / "ablation_summary_local.md"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if parts and parts[0] in ("injonly", "nopv"):
            out[parts[0]] = {"firing": float(parts[3].rstrip("%")), "inj_fppi": float(parts[4]),
                             "clean_fppi": float(parts[5]), "map": float(parts[2])}
    if set(out) != {"injonly", "nopv"}:
        raise ValueError("Could not parse injonly/nopv ablation rows")
    return out


def collect_query_roles(ds: dict) -> list:
    rows = []
    for filename in sorted(ds["arts"]):
        iid = ds["file_to_id"][filename]
        gt = ds["gt"][iid]
        arts = np.asarray([a["box"] for a in artefact_records(ds, filename)]).reshape(-1, 4)
        for q in recovered_queries(ds, filename):
            if q["raw"] < 0.05:
                continue
            physical = len(gt) and iou_one(q["box"], gt).max() >= 0.5
            artefact = (not physical) and len(arts) and iou_one(q["box"], arts).max() >= 0.3
            role = "Physical overlap" if physical else ("Artefact overlap" if artefact else "Other")
            rows.append({"file": filename, "role": role, "raw_score": q["raw"],
                         "pv_score": q["pv"], "p_art": q["p_art"]})
    return rows


def figure_ablation(datasets: dict):
    local = parse_local_ablation()
    attr_base = read_json(ATTR / "attr_ssdd_base.json")
    attr_acm = read_json(ATTR / "attr_ssdd_acm.json")
    attr_hrs_base = read_json(ATTR / "attr_hrs_base.json")
    attr_hrs_acm = read_json(ATTR / "attr_hrs_acm.json")
    methods = ["Host", "Injection only\u2020", "Role matching\u2020", "+ PV"]
    firing = [100 * attr_base["ghost_firing_rate"]["ALL"]["rate"], local["injonly"]["firing"],
              local["nopv"]["firing"], 100 * attr_acm["ghost_firing_rate"]["ALL"]["rate"]]
    inj = [summary("full_base_inj")["subsets"]["all"]["FPPI"], local["injonly"]["inj_fppi"],
           local["nopv"]["inj_fppi"], summary("full_acm_inj")["subsets"]["all"]["FPPI"]]
    clean = [summary("full_base_clean")["subsets"]["all"]["FPPI"], local["injonly"]["clean_fppi"],
             local["nopv"]["clean_fppi"], summary("full_acm_clean")["subsets"]["all"]["FPPI"]]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.4))
    x = np.arange(4)
    bars = axes[0, 0].bar(x, firing, color=[COLORS["host"], COLORS["other"], COLORS["no_pv"], COLORS["sp"]], width=0.68)
    axes[0, 0].set_xticks(x, methods); axes[0, 0].set_ylabel("Artefact firing rate (%)")
    axes[0, 0].set_title("(a) Physical-role ablation on SSDD")
    axes[0, 0].bar_label(bars, fmt="%.1f", padding=2); axes[0, 0].set_ylim(0, 16)
    w = 0.34
    b1 = axes[0, 1].bar(x - w / 2, inj, w, label="Injected FPPI", color=COLORS["sp"])
    b2 = axes[0, 1].bar(x + w / 2, clean, w, label="Clean FPPI", color=COLORS["host"])
    axes[0, 1].set_xticks(x, methods); axes[0, 1].set_ylabel("False positives per image")
    axes[0, 1].set_title("(b) False-alarm decomposition")
    axes[0, 1].legend(frameon=False); axes[0, 1].bar_label(b1, fmt="%.3f", padding=2, fontsize=7)
    axes[0, 1].bar_label(b2, fmt="%.3f", padding=2, fontsize=7); axes[0, 1].set_ylim(0, 2.35)
    types = ["ghost_o1", "ghost_o2", "sidelobe"]
    labels = ["Ghost I", "Ghost II", "Sidelobe"]
    xx = np.arange(3); width = 0.19
    series = [(attr_base, "SSDD host", "#4C78A8"), (attr_acm, "SSDD SP-DETR-N", "#72B7B2"),
              (attr_hrs_base, "HRSID host", "#F58518"), (attr_hrs_acm, "HRSID SP-DETR-N", "#E45756")]
    for j, (attr, label, color) in enumerate(series):
        vals = [100 * attr["ghost_firing_rate"][t]["rate"] for t in types]
        axes[1, 0].bar(xx + (j - 1.5) * width, vals, width, label=label, color=color)
    axes[1, 0].set_xticks(xx, labels); axes[1, 0].set_ylabel("Artefact firing rate (%)")
    axes[1, 0].set_title("(c) Artefact-type responses in two domains")
    axes[1, 0].legend(frameon=False, ncol=2, fontsize=7)
    rows = collect_query_roles(datasets["SSDD"])
    roles = ["Physical overlap", "Artefact overlap", "Other"]
    values = [[r["p_art"] for r in rows if r["role"] == role] for role in roles]
    bp = axes[1, 1].boxplot(values, tick_labels=roles, showfliers=False, patch_artist=True,
                            medianprops={"color": "black", "linewidth": 1.3})
    for patch, color in zip(bp["boxes"], [COLORS["physical"], COLORS["ghost"], COLORS["other"]]):
        patch.set_facecolor(color); patch.set_alpha(0.65)
    axes[1, 1].set_ylabel(r"Recovered $p_{art}$ (raw score $\geq 0.05$)")
    axes[1, 1].set_title("(d) Query-level PV responses by spatial role")
    axes[1, 1].set_xticks([1, 2, 3], [f"{role}\nn={len(vals)}" for role, vals in zip(roles, values)])
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2, linewidth=0.5); ax.set_axisbelow(True)
    fig.text(0.01, 0.005, "\u2020 Local ablation checkpoint/device; see the manuscript for the cross-device comparison limitation.",
             fontsize=8)
    fig.suptitle("Why physical-role learning cannot be reduced to injection-only augmentation", fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0.025, 1, 0.97), h_pad=2.0, w_pad=1.6)
    save_figure(fig, "fig10_role_ablation")
    write_csv(DATA / "fig10_ablation.csv", ["method", "firing_percent", "injected_fppi", "clean_fppi"],
              zip(methods, firing, inj, clean))
    write_csv(DATA / "fig10_query_roles.csv", ["file", "role", "raw_score", "pv_score", "p_art"],
              ([r[k] for k in ("file", "role", "raw_score", "pv_score", "p_art")] for r in rows))


def figure_tradeoff():
    host_clean, host_inj = summary("hrs_base_clean"), summary("hrs_base_inj")
    sp_clean, sp_inj = summary("hrs_acm_clean"), summary("hrs_acm_inj")
    no_clean = summary("hrs_acm_clean_nosup")
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    labels = ["Nearshore\nclean", "Nearshore\ninjected", "Offshore\nclean", "Offshore\ninjected"]
    subsets = [("near", host_clean, sp_clean), ("near", host_inj, sp_inj),
               ("off", host_clean, sp_clean), ("off", host_inj, sp_inj)]
    host_vals = [h["subsets"][s]["FPPI"] for s, h, _ in subsets]
    sp_vals = [p["subsets"][s]["FPPI"] for s, _, p in subsets]
    x = np.arange(4); w = 0.35
    b1 = axes[0].bar(x - w / 2, host_vals, w, color=COLORS["host"], label="Host")
    b2 = axes[0].bar(x + w / 2, sp_vals, w, color=COLORS["sp"], label="SP-DETR-N")
    axes[0].set_xticks(x, labels); axes[0].set_ylabel("FPPI (confidence = 0.3)")
    axes[0].set_title("(a) HRSID nearshore/offshore false alarms")
    axes[0].legend(frameon=False); axes[0].bar_label(b1, fmt="%.3f", fontsize=7, padding=2)
    axes[0].bar_label(b2, fmt="%.3f", fontsize=7, padding=2); axes[0].set_ylim(0, 2.25)
    methods = ["Host", "SP-DETR-N\nwithout PV", "SP-DETR-N\nwith PV"]
    clean_vals = [host_clean["subsets"]["all"]["FPPI"], no_clean["subsets"]["all"]["FPPI"],
                  sp_clean["subsets"]["all"]["FPPI"]]
    inj_vals = [host_inj["subsets"]["all"]["FPPI"], summary("hrs_acm_inj_nosup")["subsets"]["all"]["FPPI"],
                sp_inj["subsets"]["all"]["FPPI"]]
    xx = np.arange(3)
    b1 = axes[1].bar(xx - w / 2, clean_vals, w, color=COLORS["host"], label="Clean")
    b2 = axes[1].bar(xx + w / 2, inj_vals, w, color=COLORS["sp"], label="Injected")
    axes[1].set_xticks(xx, methods); axes[1].set_ylabel("FPPI (confidence = 0.3)")
    axes[1].set_title("(b) Zero-shot FPPI and PV contribution")
    axes[1].legend(frameon=False); axes[1].bar_label(b1, fmt="%.3f", fontsize=7, padding=2)
    axes[1].bar_label(b2, fmt="%.3f", fontsize=7, padding=2); axes[1].set_ylim(0, 1.32)
    recalls = [host_clean["gt_recall_proxy"], no_clean["gt_recall_proxy"], sp_clean["gt_recall_proxy"]]
    bars = axes[2].bar(xx, recalls, color=[COLORS["host"], COLORS["no_pv"], COLORS["sp"]], width=0.62)
    axes[2].set_xticks(xx, methods); axes[2].set_ylabel("Clean GT recall proxy")
    axes[2].set_title("(c) Reported zero-shot recall cost")
    axes[2].set_ylim(0, 0.62); axes[2].bar_label(bars, fmt="%.4f", padding=2)
    axes[2].annotate("Training-side: -3.93 pp", xy=(1, recalls[1]), xytext=(0.15, 0.30),
                     arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=8)
    axes[2].annotate("PV multiplier: -0.16 pp", xy=(2, recalls[2]), xytext=(0.85, 0.16),
                     arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2, linewidth=0.5); ax.set_axisbelow(True)
    fig.suptitle("Cross-domain benefit and the recall-false-alarm boundary (HRSID, 200 images)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.0)
    save_figure(fig, "fig11_cross_domain_tradeoff")
    rows = []
    for method, c, i, r in zip(methods, clean_vals, inj_vals, recalls):
        rows.append([method.replace("\n", " "), c, i, r])
    write_csv(DATA / "fig11_tradeoff.csv", ["method", "clean_fppi", "injected_fppi", "clean_recall_proxy"], rows)
    write_csv(DATA / "fig11_near_offshore.csv", ["condition", "host_fppi", "sp_detr_fppi"],
              ([label.replace("\n", " "), h, s] for label, h, s in zip(labels, host_vals, sp_vals)))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, header: list, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f); writer.writerow(header); writer.writerows(rows)


def source_manifest(datasets: dict, selections: dict) -> dict:
    files = [CODE / "runs" / "ablation_summary_local.md"]
    files += [FPPI / f / "summary.json" for f in (
        "full_base_clean", "full_base_inj", "full_acm_clean", "full_acm_inj",
        "hrs_base_clean", "hrs_base_inj", "hrs_acm_clean", "hrs_acm_clean_nosup",
        "hrs_acm_inj", "hrs_acm_inj_nosup")]
    files += [ATTR / f"attr_{n}.json" for n in ("ssdd_base", "ssdd_acm", "hrs_base", "hrs_acm")]
    for name, ds in datasets.items():
        files += [ds["root"] / "_annotations.coco.json", ds["root"] / "artefacts.json"]
        tag = "ssdd" if name == "SSDD" else "hrs"
        for model in ("base", "acm"):
            for condition in ("clean", "inj"):
                folder = EVAL / f"{model}_{tag}_{condition}"
                files += [folder / "coco_results_test.json", folder / "coco_results_test_nosuppress.json"]
        for kind in ("process", "detection"):
            filename = selections[name][kind][1]
            files += [image_path(ds, "clean", filename), image_path(ds, "inj", filename)]
    return {"python": platform.python_version(), "matplotlib": matplotlib.__version__,
            "font": "Times New Roman", "project_root": str(PROJECT),
            "sources": [{"path": str(p.relative_to(PROJECT)), "sha256": sha256(p)} for p in sorted(set(files))],
            "outputs": [{"path": p.name, "sha256": sha256(p)} for p in sorted(OUT.glob("fig*")) if p.is_file()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true", help="Only print deterministic real-case selections")
    args = parser.parse_args()
    setup_style(); OUT.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    datasets = {name: load_dataset(name) for name in ("SSDD", "HRSID")}
    selections = {name: select_cases(ds) for name, ds in datasets.items()}
    for name, sel in selections.items():
        print(name, "process:", sel["process"], "detection:", sel["detection"])
    if args.select_only:
        write_json(DATA / "case_selection_candidates.json", selections)
        return
    figure_process(datasets, selections)
    figure_detection(datasets, selections)
    figure_ablation(datasets)
    figure_tradeoff()
    write_json(DATA / "case_selection_candidates.json", selections)
    write_json(DATA / "manifest.json", source_manifest(datasets, selections))
    print(f"Generated figures: {OUT}")
    print(f"Plotted data and provenance: {DATA}")


if __name__ == "__main__":
    main()
