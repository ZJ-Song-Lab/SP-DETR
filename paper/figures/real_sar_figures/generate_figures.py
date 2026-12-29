# -*- coding: utf-8 -*-
r"""Generate reproducible real-SAR experiment figures for the SP-DETR paper.

Reproduce from any working directory:
    D:\3-dinghuibianyuan\code\.venv\Scripts\python.exe `
        D:\3-dinghuibianyuan\kimipaper\real_sar_figures\generate_figures.py

Inspect deterministic case rankings without rendering:
    D:\3-dinghuibianyuan\code\.venv\Scripts\python.exe `
        D:\3-dinghuibianyuan\kimipaper\real_sar_figures\generate_figures.py --select-only

All pixels, boxes and scores come from saved SSDD/HRSID observations and
experiment JSON files. Clean observations and controlled artefact injections
are always labelled separately. No detection or dense feature map is invented.
The heat map is a spatial display of query-level p_art recovered from paired
raw/PV scores for identical query boxes; it is not a backbone attention map.

Two layouts are rendered under output/minimal and output/guided. Both use
separate full-scene/ROI rows and omit box-level score labels. The guided layout
adds only key values to panel titles and is copied to output/ as the adopted
paper version (ADOPTED_VARIANT).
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
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CODE = PROJECT / "code"
OUT = HERE / "output"
DATA = HERE / "data"
SETS = CODE / "runs" / "ghost_evalset"
EVAL = CODE / "remote_artifacts" / "eval_acm"
LOCAL = CODE / "runs" / "eval_acm"
CONF = 0.3
IOU_TP = 0.5
IOU_ART = 0.3
COLORS = {
    "gt": "#00E5A0", "physical": "#35E7FF", "fp": "#FF4D4D",
    "ghost": "#FFD166", "sidelobe": "#F08CFF", "query": "#FFFFFF",
    "host": "#4C78A8", "sp": "#E45756", "roi": "#FFFFFF",
}
KIND_LABEL = {"ghost_o1": "G1", "ghost_o2": "G2", "sidelobe": "SL"}
VARIANTS = ("minimal", "guided")
ADOPTED_VARIANT = "guided"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, header: list, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_style() -> None:
    if "Times New Roman" not in {f.name for f in fm.fontManager.ttflist}:
        raise RuntimeError("Times New Roman is required but was not found")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
    })


def xyxy(box) -> np.ndarray:
    x, y, w, h = box[:4]
    return np.array([x, y, x + w, y + h], dtype=float)


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    a = np.clip(box[2] - box[0], 0, None) * np.clip(box[3] - box[1], 0, None)
    b = (np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
         * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))
    return inter / np.clip(a + b - inter, 1e-9, None)


def group_detections(records: list) -> dict:
    grouped = {}
    for record in records:
        item = dict(record)
        item["xyxy"] = xyxy(record["bbox"])
        grouped.setdefault(record["image_id"], []).append(item)
    return grouped


def load_result(folder: Path, kind: str = "raw") -> dict:
    name = "coco_results_test_nosuppress.json" if kind == "raw" else "coco_results_test.json"
    return group_detections(read_json(folder / name))


def load_dataset(short: str) -> dict:
    prefix = "ssdd" if short == "SSDD" else "hrs200"
    tag = "ssdd" if short == "SSDD" else "hrs"
    inj = SETS / f"{prefix}_inj"
    clean = SETS / f"{prefix}_clean"
    coco = read_json(inj / "_annotations.coco.json")
    images = {im["id"]: im for im in coco["images"]}
    file_to_id = {im["file_name"]: iid for iid, im in images.items()}
    gt = {iid: [] for iid in images}
    for ann in coco["annotations"]:
        gt[ann["image_id"]].append(xyxy(ann["bbox"]))
    gt = {iid: np.asarray(v, dtype=float).reshape(-1, 4) for iid, v in gt.items()}
    arts = read_json(inj / "artefacts.json")["images"]
    det = {}
    for model in ("base", "acm"):
        for condition in ("clean", "inj"):
            folder = EVAL / f"{model}_{tag}_{condition}"
            det[model, condition, "raw"] = load_result(folder, "raw")
            det[model, condition, "pv"] = load_result(folder, "pv")
    if short == "SSDD":
        for model in ("injonly", "nopv"):
            for condition in ("clean", "inj"):
                folder = LOCAL / f"abl_{model}_ssdd_{condition}"
                det[model, condition, "raw"] = load_result(folder, "raw")
    return {"name": short, "clean": clean, "inj": inj, "images": images,
            "file_to_id": file_to_id, "gt": gt, "arts": arts, "det": det}


def image_path(ds: dict, condition: str, filename: str) -> Path:
    return ds[condition] / filename


def load_image(ds: dict, condition: str, filename: str) -> np.ndarray:
    return np.asarray(Image.open(image_path(ds, condition, filename)).convert("RGB"))


def artefact_records(ds: dict, filename: str) -> list:
    record = ds["arts"].get(filename, {"boxes": [], "kinds": [], "source": []})
    return [{"box": np.asarray(b, dtype=float), "kind": k, "source": s}
            for b, k, s in zip(record["boxes"], record["kinds"], record["source"])]


def detection_stats(detections: list, gt: np.ndarray, conf: float = CONF) -> dict:
    kept = [d for d in detections if d["score"] >= conf]
    physical = [d for d in kept if len(gt) and iou_one(d["xyxy"], gt).max() >= IOU_TP]
    return {"n_reported": len(kept), "n_physical": len(physical),
            "n_fp": len(kept) - len(physical)}


def fired_indices(artefacts: list, detections: list, gt: np.ndarray,
                  conf: float = CONF) -> list:
    fired = []
    for index, artefact in enumerate(artefacts):
        hit = False
        for det in detections:
            if det["score"] < conf:
                continue
            if iou_one(artefact["box"], det["xyxy"][None])[0] < IOU_ART:
                continue
            max_gt = iou_one(det["xyxy"], gt).max() if len(gt) else 0.0
            if max_gt < IOU_TP:
                hit = True
                break
        if hit:
            fired.append(index)
    return fired


def recovered_queries(ds: dict, filename: str, condition: str = "inj") -> list:
    iid = ds["file_to_id"][filename]
    raw = ds["det"]["acm", condition, "raw"].get(iid, [])
    pv = ds["det"]["acm", condition, "pv"].get(iid, [])
    if len(raw) != len(pv):
        raise ValueError(f"Raw/PV query count mismatch for {filename}")
    queries = []
    for index, (r, s) in enumerate(zip(raw, pv)):
        if not np.allclose(r["xyxy"], s["xyxy"], atol=1e-5):
            raise ValueError(f"Raw/PV query box mismatch for {filename}")
        p_art = float(np.clip(1.0 - s["score"] / max(r["score"], 1e-12), 0, 1))
        queries.append({"query_index": index, "box": r["xyxy"],
                        "raw": float(r["score"]), "pv": float(s["score"]),
                        "p_art": p_art})
    return queries


def clean_candidates(ds: dict) -> list:
    rows = []
    for filename, iid in ds["file_to_id"].items():
        gt = ds["gt"][iid]
        if not 1 <= len(gt) <= 8:
            continue
        host = ds["det"]["base", "clean", "raw"].get(iid, [])
        sp = ds["det"]["acm", "clean", "pv"].get(iid, [])
        hs, ss = detection_stats(host, gt), detection_stats(sp, gt)
        if not hs["n_physical"] or not ss["n_physical"] or ss["n_fp"] > 1:
            continue
        score = (4 * ss["n_physical"] + 2 * hs["n_physical"] - 3 * ss["n_fp"]
                 - 0.4 * hs["n_fp"] - 0.3 * len(gt)
                 + 1.5 * int(ss["n_physical"] >= hs["n_physical"]))
        rows.append({"dataset": ds["name"], "file": filename, "n_gt": len(gt),
                     "host": hs, "sp": ss, "score": float(score)})
    return sorted(rows, key=lambda r: (-r["score"], r["file"]))


def injection_candidates(ds: dict) -> list:
    rows = []
    for filename in sorted(ds["arts"]):
        iid = ds["file_to_id"][filename]
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        if not 1 <= len(arts) <= 8 or not 1 <= len(gt) <= 8:
            continue
        host = ds["det"]["base", "inj", "raw"].get(iid, [])
        sp = ds["det"]["acm", "inj", "pv"].get(iid, [])
        hf = set(fired_indices(arts, host, gt))
        sf = set(fired_indices(arts, sp, gt))
        resolved = sorted(hf - sf)
        hs, ss = detection_stats(host, gt), detection_stats(sp, gt)
        if not resolved or ss["n_fp"] > hs["n_fp"] or ss["n_physical"] + 1 < hs["n_physical"]:
            continue
        score = (30 * len(resolved) + 4 * len(hf) + 2 * (hs["n_fp"] - ss["n_fp"])
                 - len(arts) - 0.4 * len(gt) - 2 * ss["n_fp"])
        rows.append({"dataset": ds["name"], "file": filename, "n_gt": len(gt),
                     "n_artefacts": len(arts), "host_fired": sorted(hf),
                     "sp_fired": sorted(sf), "resolved": resolved,
                     "host": hs, "sp": ss, "score": float(score)})
    return sorted(rows, key=lambda r: (-r["score"], r["file"]))


def heatmap_candidates(ds: dict) -> list:
    rows = []
    for filename in sorted(ds["arts"]):
        iid = ds["file_to_id"][filename]
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        if not arts or len(arts) > 10 or len(gt) > 12:
            continue
        art_boxes = np.asarray([a["box"] for a in arts]).reshape(-1, 4)
        queries = recovered_queries(ds, filename)
        candidates = []
        for q in queries:
            if q["raw"] < 0.05:
                continue
            art_iou = iou_one(q["box"], art_boxes)
            gt_iou = iou_one(q["box"], gt).max() if len(gt) else 0.0
            if art_iou.max() >= IOU_ART and gt_iou < IOU_TP and q["p_art"] >= 0.05:
                item = dict(q)
                item["artefact_index"] = int(art_iou.argmax())
                item["artefact_iou"] = float(art_iou.max())
                item["gt_iou"] = float(gt_iou)
                candidates.append(item)
        if not candidates:
            continue
        best = max(candidates, key=lambda q: (q["p_art"], q["raw"]))
        score = 2 * best["p_art"] + 1.5 * min(best["raw"] / CONF, 1.0) + 0.05 * len(candidates)
        rows.append({"dataset": ds["name"], "file": filename, "n_gt": len(gt),
                     "n_artefacts": len(arts), "n_art_queries": len(candidates),
                     "best_query": best, "score": float(score)})
    return sorted(rows, key=lambda r: (-r["score"], r["file"]))


def process_candidates(ds: dict) -> list:
    rows = []
    for filename in sorted(ds["arts"]):
        iid = ds["file_to_id"][filename]
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        kinds = {a["kind"] for a in arts}
        if not ("sidelobe" in kinds and any(k.startswith("ghost") for k in kinds)):
            continue
        if not 2 <= len(arts) <= 7 or not 1 <= len(gt) <= 7:
            continue
        clean = load_image(ds, "clean", filename).astype(float)
        inj = load_image(ds, "inj", filename).astype(float)
        diff = np.abs(inj - clean).mean(axis=2)
        vals = []
        for a in arts:
            x1, y1, x2, y2 = a["box"]
            crop = diff[int(max(y1, 0)):int(min(y2, diff.shape[0])),
                        int(max(x1, 0)):int(min(x2, diff.shape[1]))]
            if crop.size:
                vals.append(float(crop.mean()))
        visibility = float(np.mean(vals)) if vals else 0.0
        mask = np.zeros(diff.shape, dtype=bool)
        for a in arts:
            x1, y1, x2, y2 = a["box"]
            mask[max(int(y1) - 8, 0):min(int(y2) + 8, diff.shape[0]),
                 max(int(x1) - 8, 0):min(int(x2) + 8, diff.shape[1])] = True
        outside_change = float(diff[~mask].mean()) if np.any(~mask) else 0.0
        contrast = visibility / (outside_change + 1.0)
        rows.append({"dataset": ds["name"], "file": filename, "n_gt": len(gt),
                     "n_artefacts": len(arts), "kinds": sorted(kinds),
                     "mean_artefact_change_8bit": visibility,
                     "outside_artefact_change_8bit": outside_change,
                     "artefact_to_outside_change_ratio": contrast,
                     "score": 4 * np.log1p(contrast) + 0.03 * visibility
                              - 0.04 * len(arts) - 0.02 * len(gt)})
    return sorted(rows, key=lambda r: (-r["score"], r["file"]))


def ablation_candidates(ds: dict) -> list:
    if ds["name"] != "SSDD":
        return []
    rows = []
    for filename in sorted(ds["arts"]):
        iid = ds["file_to_id"][filename]
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        if not 1 <= len(arts) <= 8 or not 1 <= len(gt) <= 8:
            continue
        methods = {
            "host": ds["det"]["base", "inj", "raw"].get(iid, []),
            "injonly": ds["det"]["injonly", "inj", "raw"].get(iid, []),
            "nopv": ds["det"]["nopv", "inj", "raw"].get(iid, []),
            "full_raw": ds["det"]["acm", "inj", "raw"].get(iid, []),
        }
        stats = {k: detection_stats(v, gt) for k, v in methods.items()}
        fired = {k: fired_indices(arts, v, gt) for k, v in methods.items()}
        incremental = len(fired["injonly"]) - len(fired["nopv"])
        full_regression = (not set(fired["full_raw"]).issubset(fired["nopv"])
                           or stats["full_raw"]["n_fp"] > stats["nopv"]["n_fp"])
        if incremental <= 0 or full_regression:
            continue
        score = (35 * incremental + 8 * (len(fired["host"]) - len(fired["nopv"]))
                 + 3 * (stats["host"]["n_fp"] - stats["full_raw"]["n_fp"])
                 - len(arts) - 0.3 * len(gt))
        rows.append({"dataset": ds["name"], "file": filename, "n_gt": len(gt),
                     "n_artefacts": len(arts), "stats": stats, "fired": fired,
                     "injonly_to_nopv_firing_reduction": incremental,
                     "score": float(score)})
    return sorted(rows, key=lambda r: (-r["score"], r["file"]))


def choose_diverse(rows: list, count: int) -> list:
    chosen = []
    for row in rows:
        if row["n_gt"] > 6 and any(r["n_gt"] > 6 for r in chosen):
            continue
        chosen.append(row)
        if len(chosen) == count:
            break
    if len(chosen) < count:
        for row in rows:
            if row not in chosen:
                chosen.append(row)
            if len(chosen) == count:
                break
    return chosen


def select_all(datasets: dict) -> dict:
    rankings = {}
    selections = {}
    for name, ds in datasets.items():
        rankings[name] = {
            "clean": clean_candidates(ds), "injection": injection_candidates(ds),
            "heatmap": heatmap_candidates(ds), "process": process_candidates(ds),
        }
        selections[name] = {
            "clean": choose_diverse(rankings[name]["clean"], 2),
            "injection": choose_diverse(rankings[name]["injection"], 2),
            "heatmap": rankings[name]["heatmap"][0],
            "process": rankings[name]["process"][0],
        }
    rankings["SSDD"]["ablation"] = ablation_candidates(datasets["SSDD"])
    selections["SSDD"]["ablation"] = choose_diverse(rankings["SSDD"]["ablation"], 2)
    return {"rankings": rankings, "selections": selections}


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def short_name(filename: str) -> str:
    stem = Path(filename).stem
    return stem.split("_")[0] if stem.startswith("P") else stem


def draw_box(ax, box, color, lw=1.2, ls="-", zorder=6):
    x1, y1, x2, y2 = box
    ax.add_patch(Rectangle((x1, y1), max(x2 - x1, 0), max(y2 - y1, 0),
                           fill=False, edgecolor=color, linewidth=lw,
                           linestyle=ls, zorder=zorder, clip_on=True))


def show_scene(ax, img: np.ndarray, title: str, **imshow_kwargs):
    image = ax.imshow(img, **imshow_kwargs)
    ax.set_title(title, pad=5)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#555555")
    return image


def draw_roles(ax, gt: np.ndarray, artefacts: list, labels: bool = False,
               arrows: bool = False, draw_gt: bool = True, lw: float = 1.1):
    if draw_gt:
        for index, box in enumerate(gt):
            draw_box(ax, box, COLORS["gt"], lw=lw)
            if labels:
                ax.text(box[0], max(box[1] - 4, 9), f"P{index + 1}",
                        color=COLORS["gt"], fontsize=7, zorder=9, clip_on=True,
                        bbox={"facecolor": "black", "alpha": 0.65, "pad": 0.5,
                              "edgecolor": "none"})
    for index, artefact in enumerate(artefacts):
        color = COLORS["sidelobe"] if artefact["kind"] == "sidelobe" else COLORS["ghost"]
        box = artefact["box"]
        draw_box(ax, box, color, lw=lw, ls=(0, (4, 2)))
        if labels:
            ax.text(box[0], max(box[1] - 4, 9), KIND_LABEL[artefact["kind"]],
                    color=color, fontsize=7, zorder=9, clip_on=True,
                    bbox={"facecolor": "black", "alpha": 0.65, "pad": 0.5,
                          "edgecolor": "none"})
        if arrows and 0 <= int(artefact["source"]) < len(gt):
            source = gt[int(artefact["source"])]
            start = ((source[0] + source[2]) / 2, (source[1] + source[3]) / 2)
            end = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            ax.annotate("", xy=end, xytext=start, zorder=5,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8,
                                    "linestyle": "--", "alpha": 0.8})


def draw_detections(ax, detections: list, gt: np.ndarray, conf: float = CONF,
                    scores: bool = False, max_boxes: int = 40, lw: float = 1.25):
    kept = [d for d in detections if d["score"] >= conf]
    kept = sorted(kept, key=lambda d: d["score"], reverse=True)[:max_boxes]
    for det in reversed(kept):
        physical = bool(len(gt) and iou_one(det["xyxy"], gt).max() >= IOU_TP)
        color = COLORS["physical"] if physical else COLORS["fp"]
        box = det["xyxy"]
        draw_box(ax, box, color, lw=lw)
        if scores:
            ax.text(box[0], max(box[1] - 3, 8), f"{det['score']:.2f}",
                    color=color, fontsize=6.5, zorder=9, clip_on=True,
                    bbox={"facecolor": "black", "alpha": 0.67, "pad": 0.4,
                          "edgecolor": "none"})


def roi_from_boxes(boxes: list, shape, min_size: int, margin: float = 25) -> list:
    h, w = shape[:2]
    valid = [np.asarray(b, dtype=float) for b in boxes if np.asarray(b).size == 4]
    if not valid:
        return [0, 0, w, h]
    boxes_arr = np.asarray(valid).reshape(-1, 4)
    x1, y1 = np.min(boxes_arr[:, :2], axis=0) - margin
    x2, y2 = np.max(boxes_arr[:, 2:], axis=0) + margin
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    width, height = max(x2 - x1, min_size), max(y2 - y1, min_size)
    x1, x2 = cx - width / 2, cx + width / 2
    y1, y2 = cy - height / 2, cy + height / 2
    if x1 < 0:
        x2 -= x1; x1 = 0
    if y1 < 0:
        y2 -= y1; y1 = 0
    if x2 > w:
        x1 -= x2 - w; x2 = w
    if y2 > h:
        y1 -= y2 - h; y2 = h
    return [int(max(x1, 0)), int(max(y1, 0)), int(min(x2, w)), int(min(y2, h))]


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
        gaussian = q["p_art"] * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        heat[ya:yb, xa:xb] = np.maximum(heat[ya:yb, xa:xb], gaussian)
    return heat


def detection_legend(include_roles: bool = True):
    handles = [Line2D([0], [0], color=COLORS["physical"], lw=1.6,
                      label="Physical-consistent detection"),
               Line2D([0], [0], color=COLORS["fp"], lw=1.6, label="False positive")]
    if include_roles:
        handles += [Line2D([0], [0], color=COLORS["gt"], lw=1.4, label="Physical GT"),
                    Line2D([0], [0], color=COLORS["ghost"], lw=1.4, ls="--",
                           label="Injected azimuth ghost"),
                    Line2D([0], [0], color=COLORS["sidelobe"], lw=1.4, ls="--",
                           label="Injected sidelobe")]
    return handles


def save_figure(fig, stem: str, variant: str):
    folder = OUT / variant
    folder.mkdir(parents=True, exist_ok=True)
    pdf_metadata = {"CreationDate": None, "ModDate": None}
    fig.savefig(folder / f"{stem}.png", dpi=220)
    fig.savefig(folder / f"{stem}.pdf", metadata=pdf_metadata)
    if variant == ADOPTED_VARIANT:
        fig.savefig(OUT / f"{stem}.png", dpi=220)
        fig.savefig(OUT / f"{stem}.pdf", metadata=pdf_metadata)
    plt.close(fig)


def set_zoom(ax, roi: list) -> None:
    ax.set_xlim(roi[0], roi[2])
    ax.set_ylim(roi[3], roi[1])


def roi_score_suffix(variant: str, detections: list, roi: list,
                     conf: float = CONF) -> str:
    if variant != "guided":
        return ""
    kept = []
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        if det["score"] >= conf and roi[0] <= (x1 + x2) / 2 <= roi[2] \
                and roi[1] <= (y1 + y2) / 2 <= roi[3]:
            kept.append(float(det["score"]))
    if not kept:
        return ", none"
    return f", max={max(kept):.2f}"


def focus_fp_suffix(variant: str, detections: list, artefact: dict,
                    gt: np.ndarray) -> str:
    if variant != "guided":
        return ""
    scores = [float(d["score"]) for d in detections if d["score"] >= CONF
              and iou_one(artefact["box"], d["xyxy"][None])[0] >= IOU_ART
              and (not len(gt) or iou_one(d["xyxy"], gt).max() < IOU_TP)]
    return f", focus FP={max(scores):.2f}" if scores else ", focus FP=none"


def clean_roi(gt: np.ndarray, host: list, sp: list, shape, dataset: str) -> list:
    missed = []
    for index, box in enumerate(gt):
        host_hit = any(d["score"] >= CONF and iou_one(d["xyxy"], box[None])[0] >= IOU_TP
                       for d in host)
        sp_hit = any(d["score"] >= CONF and iou_one(d["xyxy"], box[None])[0] >= IOU_TP
                     for d in sp)
        if host_hit and not sp_hit:
            missed.append(index)
    if missed:
        index = missed[0]
    else:
        areas = np.clip(gt[:, 2] - gt[:, 0], 0, None) * np.clip(gt[:, 3] - gt[:, 1], 0, None)
        index = int(areas.argmax())
    return roi_from_boxes([gt[index]], shape, 180 if dataset == "SSDD" else 250, margin=35)


def figure_clean_gallery(datasets: dict, selections: dict, variant: str):
    cases = [(name, row) for name in ("SSDD", "HRSID") for row in selections[name]["clean"]]
    fig, axes = plt.subplots(2 * len(cases), 3, figsize=(14.4, 22.0))
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.028, top=0.94,
                        hspace=0.34, wspace=0.07)
    exported = []
    for case_index, (name, case) in enumerate(cases):
        ds = datasets[name]
        filename = case["file"]
        iid = ds["file_to_id"][filename]
        img = load_image(ds, "clean", filename)
        gt = ds["gt"][iid]
        host = ds["det"]["base", "clean", "raw"].get(iid, [])
        sp = ds["det"]["acm", "clean", "pv"].get(iid, [])
        roi = clean_roi(gt, host, sp, img.shape, name)
        hs, ss = detection_stats(host, gt), detection_stats(sp, gt)
        for zoom in (False, True):
            row = 2 * case_index + int(zoom)
            panels = [
                (f"Clean + GT | {name} {short_name(filename)}", None),
                (f"Host | Det.={hs['n_reported']}, FP={hs['n_fp']}", host),
                (f"SP-DETR-N | Det.={ss['n_reported']}, FP={ss['n_fp']}", sp),
            ]
            for col, (title, detections) in enumerate(panels):
                ax = axes[row, col]
                label = chr(ord("a") + row * 3 + col)
                if zoom:
                    title = ["Clean + GT | ROI", "Host | ROI", "SP-DETR-N | ROI"][col]
                    if col:
                        title += roi_score_suffix(variant, detections, roi)
                show_scene(ax, img, f"({label}) {title}")
                if col == 0:
                    draw_roles(ax, gt, [], draw_gt=True, lw=0.9)
                else:
                    draw_detections(ax, detections, gt, lw=1.1)
                if zoom:
                    set_zoom(ax, roi)
                else:
                    draw_box(ax, roi, COLORS["roi"], lw=0.8, ls=(0, (3, 2)), zorder=10)
        exported.append({"dataset": name, "file": filename, "condition": "clean",
                         "n_gt": len(gt), "host": hs, "sp": ss, "roi_xyxy": roi})
    fig.legend(handles=detection_legend(include_roles=False) +
               [Line2D([0], [0], color=COLORS["gt"], lw=1.4, label="Physical GT")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.974))
    fig.suptitle("Real clean-SAR detections: full scenes and separate matched-ROI rows",
                 fontsize=15, y=0.994)
    fig.text(0.01, 0.005,
             "Confidence = 0.3. No artefact injection. Box-level scores are omitted; guided titles report only one ROI maximum.",
             fontsize=9)
    save_figure(fig, "fig12_clean_sar_detection", variant)
    write_json(DATA / "fig12_clean_cases.json", serializable(exported))
    write_csv(DATA / "fig12_clean_cases.csv",
              ["dataset", "file", "n_gt", "host_detections", "host_fp",
               "sp_detections", "sp_fp", "roi_xyxy"],
              ([r["dataset"], r["file"], r["n_gt"], r["host"]["n_reported"],
                r["host"]["n_fp"], r["sp"]["n_reported"], r["sp"]["n_fp"],
                r["roi_xyxy"]] for r in exported))


def resolved_roi(case: dict, artefacts: list, gt: np.ndarray, host: list,
                 shape, dataset: str) -> tuple[list, int]:
    best_index, best_score = case["resolved"][0], -1.0
    for index in case["resolved"]:
        scores = [d["score"] for d in host if d["score"] >= CONF
                  and iou_one(artefacts[index]["box"], d["xyxy"][None])[0] >= IOU_ART
                  and (not len(gt) or iou_one(d["xyxy"], gt).max() < IOU_TP)]
        score = max(scores, default=0.0)
        if score > best_score:
            best_index, best_score = index, score
    artefact = artefacts[best_index]
    boxes = [artefact["box"]]
    if 0 <= int(artefact["source"]) < len(gt):
        boxes.append(gt[int(artefact["source"])])
    return roi_from_boxes(boxes, shape, 170 if dataset == "SSDD" else 250, margin=28), best_index


def figure_injected_gallery(datasets: dict, selections: dict, variant: str):
    cases = [(name, row) for name in ("SSDD", "HRSID") for row in selections[name]["injection"]]
    fig, axes = plt.subplots(2 * len(cases), 3, figsize=(14.4, 22.0))
    fig.subplots_adjust(left=0.035, right=0.985, bottom=0.028, top=0.94,
                        hspace=0.34, wspace=0.07)
    exported = []
    for case_index, (name, case) in enumerate(cases):
        ds = datasets[name]
        filename = case["file"]
        iid = ds["file_to_id"][filename]
        img = load_image(ds, "inj", filename)
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        host = ds["det"]["base", "inj", "raw"].get(iid, [])
        sp = ds["det"]["acm", "inj", "pv"].get(iid, [])
        roi, focus = resolved_roi(case, arts, gt, host, img.shape, name)
        hs, ss = detection_stats(host, gt), detection_stats(sp, gt)
        for zoom in (False, True):
            row = 2 * case_index + int(zoom)
            panels = [
                (f"Injection + roles | {name} {short_name(filename)}", None),
                (f"Host raw | Det.={hs['n_reported']}, FP={hs['n_fp']}", host),
                (f"SP-DETR-N final | Det.={ss['n_reported']}, FP={ss['n_fp']}", sp),
            ]
            for col, (title, detections) in enumerate(panels):
                ax = axes[row, col]
                label = chr(ord("a") + row * 3 + col)
                if zoom:
                    title = ["Injection + roles | ROI", "Host raw | ROI",
                             "SP-DETR-N final | ROI"][col]
                    if col:
                        title += focus_fp_suffix(variant, detections, arts[focus], gt)
                show_scene(ax, img, f"({label}) {title}")
                if col == 0:
                    draw_roles(ax, gt, arts, draw_gt=True, lw=0.85)
                else:
                    draw_detections(ax, detections, gt, lw=1.1)
                    if zoom:
                        art = arts[focus]
                        color = COLORS["sidelobe"] if art["kind"] == "sidelobe" else COLORS["ghost"]
                        draw_box(ax, art["box"], color, lw=0.8, ls=(0, (4, 2)))
                if zoom:
                    set_zoom(ax, roi)
                else:
                    draw_box(ax, roi, COLORS["roi"], lw=0.8, ls=(0, (3, 2)), zorder=10)
        exported.append({"dataset": name, "file": filename, "condition": "controlled_injection",
                         "n_gt": len(gt), "n_artefacts": len(arts),
                         "focus_artefact_index": focus, "resolved": case["resolved"],
                         "host": hs, "sp": ss, "roi_xyxy": roi})
    fig.legend(handles=detection_legend(), loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, 0.974))
    fig.suptitle("Real controlled-injection SAR: full scenes and separate matched-ROI rows",
                 fontsize=15, y=0.994)
    fig.text(0.01, 0.005,
             "Confidence = 0.3. Dashed boxes are injected roles, not physical GT. Only the focused artefact is repeated in detection ROI panels.",
             fontsize=9)
    save_figure(fig, "fig13_injected_sar_detection", variant)
    write_json(DATA / "fig13_injected_cases.json", serializable(exported))
    write_csv(DATA / "fig13_injected_cases.csv",
              ["dataset", "file", "n_gt", "n_artefacts", "resolved_count",
               "host_detections", "host_fp", "sp_detections", "sp_fp", "roi_xyxy"],
              ([r["dataset"], r["file"], r["n_gt"], r["n_artefacts"], len(r["resolved"]),
                r["host"]["n_reported"], r["host"]["n_fp"], r["sp"]["n_reported"],
                r["sp"]["n_fp"], r["roi_xyxy"]] for r in exported))


def figure_process(datasets: dict, selections: dict, variant: str):
    fig, axes = plt.subplots(4, 4, figsize=(17.8, 14.2))
    fig.subplots_adjust(left=0.035, right=0.95, bottom=0.045, top=0.91,
                        hspace=0.38, wspace=0.22)
    exported = []
    for case_index, name in enumerate(("SSDD", "HRSID")):
        ds = datasets[name]
        case = selections[name]["process"]
        filename = case["file"]
        iid = ds["file_to_id"][filename]
        clean = load_image(ds, "clean", filename)
        inj = load_image(ds, "inj", filename)
        diff = np.abs(inj.astype(np.int16) - clean.astype(np.int16)).mean(axis=2)
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        changes = []
        for art in arts:
            x1, y1, x2, y2 = np.asarray(art["box"], dtype=int)
            crop = diff[max(y1, 0):min(y2, diff.shape[0]), max(x1, 0):min(x2, diff.shape[1])]
            changes.append(float(crop.mean()) if crop.size else 0.0)
        focus = int(np.argmax(changes))
        boxes = [arts[focus]["box"]]
        if 0 <= int(arts[focus]["source"]) < len(gt):
            boxes.append(gt[int(arts[focus]["source"])])
        roi = roi_from_boxes(boxes, clean.shape, 190 if name == "SSDD" else 270, margin=30)
        vmax = float(max(20.0, np.percentile(diff, 99.5)))
        for zoom in (False, True):
            row = 2 * case_index + int(zoom)
            titles = [
                f"Clean observation | {name} {short_name(filename)}",
                "Controlled injected observation",
                "Absolute pixel change |injected - clean|",
                "ACM role targets | source -> copies",
            ]
            for col, title in enumerate(titles):
                ax = axes[row, col]
                label = chr(ord("a") + row * 4 + col)
                if zoom:
                    title = ["Clean | ROI", "Injected | ROI", "Pixel change | ROI",
                             "Role targets | ROI"][col]
                if col == 2:
                    diff_im = show_scene(ax, diff, f"({label}) {title}",
                                         cmap="magma", vmin=0, vmax=vmax)
                else:
                    show_scene(ax, clean if col == 0 else inj, f"({label}) {title}")
                if col == 0:
                    draw_roles(ax, gt, [], draw_gt=True, lw=0.9)
                elif col == 2:
                    draw_roles(ax, gt, arts, draw_gt=False, lw=0.8)
                elif col == 3:
                    draw_roles(ax, gt, arts, labels=bool(zoom and variant == "guided"),
                               arrows=True, lw=0.9)
                if zoom:
                    set_zoom(ax, roi)
                else:
                    draw_box(ax, roi, COLORS["roi"], lw=0.8, ls=(0, (3, 2)), zorder=10)
                    if col == 2:
                        cb = fig.colorbar(diff_im, ax=ax, fraction=0.046, pad=0.02)
                        cb.set_label("Mean |change| (8-bit)")
        exported.append({"dataset": name, "clean_file": filename, "injected_file": filename,
                         "n_gt": len(gt), "n_artefacts": len(arts),
                         "focus_artefact_index": focus,
                         "focus_artefact_change_8bit": changes[focus],
                         "mean_artefact_change_8bit": float(np.mean(changes)),
                         "outside_artefact_change_8bit": case["outside_artefact_change_8bit"],
                         "artefact_to_outside_change_ratio": case["artefact_to_outside_change_ratio"],
                         "difference_colorbar_vmax": vmax, "roi_xyxy": roi,
                         "artefact_changes_8bit": changes})
    handles = [Line2D([0], [0], color=COLORS["gt"], lw=1.5, label="Physical source (P)"),
               Line2D([0], [0], color=COLORS["ghost"], lw=1.5, ls="--",
                      label="Azimuth ghost (G1/G2)"),
               Line2D([0], [0], color=COLORS["sidelobe"], lw=1.5, ls="--",
                      label="Sidelobe (SL)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Intermediate evidence: full scenes with separate measured-change and role-target ROIs",
                 fontsize=14.5, y=0.994)
    fig.text(0.01, 0.007,
             "The change map uses the saved clean/injected pixel pair. Full and ROI panels share the same color scale.",
             fontsize=9)
    save_figure(fig, "fig14_injection_role_process", variant)
    write_json(DATA / "fig14_process_cases.json", serializable(exported))
    write_csv(DATA / "fig14_process.csv",
              ["dataset", "file", "n_gt", "n_artefacts", "mean_artefact_change_8bit",
               "outside_artefact_change_8bit", "artefact_to_outside_change_ratio",
               "focus_artefact_change_8bit", "roi_xyxy"],
              ([r["dataset"], r["clean_file"], r["n_gt"], r["n_artefacts"],
                r["mean_artefact_change_8bit"], r["outside_artefact_change_8bit"],
                r["artefact_to_outside_change_ratio"], r["focus_artefact_change_8bit"],
                r["roi_xyxy"]] for r in exported))


def figure_query_heatmaps(datasets: dict, selections: dict, variant: str):
    fig, axes = plt.subplots(4, 5, figsize=(20.5, 15.5))
    fig.subplots_adjust(left=0.025, right=0.96, bottom=0.045, top=0.91,
                        hspace=0.4, wspace=0.22)
    exported = []
    query_rows = []
    for case_index, name in enumerate(("SSDD", "HRSID")):
        ds = datasets[name]
        case = selections[name]["heatmap"]
        filename = case["file"]
        iid = ds["file_to_id"][filename]
        img = load_image(ds, "inj", filename)
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        art_boxes = np.asarray([a["box"] for a in arts]).reshape(-1, 4)
        queries = recovered_queries(ds, filename)
        best = case["best_query"]
        focus = arts[int(best["artefact_index"])]
        roi = roi_from_boxes([best["box"], focus["box"]], img.shape,
                             170, margin=35)
        host = ds["det"]["base", "inj", "raw"].get(iid, [])
        raw = ds["det"]["acm", "inj", "raw"].get(iid, [])
        pv = ds["det"]["acm", "inj", "pv"].get(iid, [])
        heat = query_heatmap(img.shape, queries)
        hs = detection_stats(host, gt)
        for zoom in (False, True):
            row = 2 * case_index + int(zoom)
            titles = [
                f"Injected SAR + roles | {name} {short_name(filename)}",
                f"Host raw | Det.={hs['n_reported']}, FP={hs['n_fp']}",
                "SP raw queries | score >= 0.05",
                "Recovered query artefact probability",
                "PV-modulated queries | score >= 0.05",
            ]
            for col, title in enumerate(titles):
                ax = axes[row, col]
                label = chr(ord("a") + row * 5 + col)
                if zoom:
                    title = ["Roles | ROI", "Host raw | ROI", "SP raw | ROI",
                             "Query heat | ROI", "PV-modulated | ROI"][col]
                    if col == 1:
                        title += roi_score_suffix(variant, host, roi)
                    elif col == 2 and variant == "guided":
                        title += f" | q*={best['raw']:.3f}"
                    elif col == 4 and variant == "guided":
                        title += f" | q*={best['pv']:.3f}"
                    elif col == 3:
                        title = (f"q*: raw={best['raw']:.3f}, PV={best['pv']:.3f}\n"
                                 f"p_art={best['p_art']:.3f}, IoU_art={best['artefact_iou']:.3f}")
                show_scene(ax, img, f"({label}) {title}")
                if col == 0:
                    draw_roles(ax, gt, arts, lw=0.75)
                elif col == 1:
                    draw_detections(ax, host, gt, conf=CONF, lw=1.0)
                elif col in (2, 4):
                    detections = raw if col == 2 else pv
                    draw_detections(ax, detections, gt, conf=0.05, max_boxes=25, lw=0.9)
                else:
                    heat_im = ax.imshow(np.ma.masked_less(heat, 0.01), cmap="turbo",
                                        vmin=0, vmax=1, alpha=0.78,
                                        interpolation="nearest")
                if col in (0, 2, 3, 4):
                    draw_box(ax, best["box"], COLORS["query"], lw=1.35, zorder=12)
                if zoom:
                    set_zoom(ax, roi)
                else:
                    draw_box(ax, roi, COLORS["roi"], lw=0.8, ls=(0, (3, 2)), zorder=10)
                    if col == 3:
                        cb = fig.colorbar(heat_im, ax=ax, fraction=0.046, pad=0.02)
                        cb.set_label("Recovered query p_art")
        artefact_queries = []
        for q in queries:
            if q["raw"] < 0.05:
                continue
            art_iou = iou_one(q["box"], art_boxes)
            gt_iou = float(iou_one(q["box"], gt).max()) if len(gt) else 0.0
            if art_iou.max() >= IOU_ART and gt_iou < IOU_TP:
                item = {"dataset": name, "file": filename, "query_index": q["query_index"],
                        "raw_score": q["raw"], "pv_score": q["pv"], "p_art": q["p_art"],
                        "artefact_index": int(art_iou.argmax()),
                        "artefact_iou": float(art_iou.max()), "gt_iou": gt_iou,
                        "box_xyxy": q["box"]}
                artefact_queries.append(item)
                query_rows.append(item)
        exported.append({"dataset": name, "file": filename, "condition": "controlled_injection",
                         "n_gt": len(gt), "n_artefacts": len(arts), "host": hs,
                         "selected_query": best, "roi_xyxy": roi,
                         "n_heat_queries": sum(q["raw"] >= 0.05 and q["p_art"] >= 0.005
                                               for q in queries),
                         "artefact_overlap_queries": artefact_queries})
    fig.legend(handles=detection_legend(), loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Query-level physical-validity evidence: full scenes and separate matched-ROI rows",
                 fontsize=15, y=0.994)
    fig.text(0.01, 0.007,
             "White box = q*. p_art = clip(1 - score_PV / score_raw, 0, 1). Gaussian splats are query locations, not dense backbone attention.",
             fontsize=9)
    save_figure(fig, "fig15_query_artefact_heatmap", variant)
    write_json(DATA / "fig15_heatmap_cases.json", serializable(exported))
    write_csv(DATA / "fig15_artefact_queries.csv",
              ["dataset", "file", "query_index", "raw_score", "pv_score", "p_art",
               "artefact_index", "artefact_iou", "gt_iou", "box_xyxy"],
              ([r[k] for k in ("dataset", "file", "query_index", "raw_score", "pv_score",
                               "p_art", "artefact_index", "artefact_iou", "gt_iou", "box_xyxy")]
               for r in query_rows))


def figure_same_case_ablation(datasets: dict, selections: dict, variant: str):
    ds = datasets["SSDD"]
    cases = selections["SSDD"]["ablation"][:1]
    if not cases:
        raise RuntimeError("No same-case ablation example satisfies the display criteria")
    fig, axes = plt.subplots(2 * len(cases), 5,
                             figsize=(20.2, 10.5 * len(cases)), squeeze=False)
    fig.subplots_adjust(left=0.03, right=0.985, bottom=0.065, top=0.855,
                        hspace=0.42, wspace=0.09)
    exported = []
    for case_index, case in enumerate(cases):
        filename = case["file"]
        iid = ds["file_to_id"][filename]
        img = load_image(ds, "inj", filename)
        gt = ds["gt"][iid]
        arts = artefact_records(ds, filename)
        roi = roi_from_boxes(list(gt) + [a["box"] for a in arts], img.shape, 210, margin=25)
        methods = [
            ("input", "Injected SAR + roles", None),
            ("host", "Host raw", ds["det"]["base", "inj", "raw"].get(iid, [])),
            ("injonly", "Injection only raw", ds["det"]["injonly", "inj", "raw"].get(iid, [])),
            ("nopv", "ACM without PV raw", ds["det"]["nopv", "inj", "raw"].get(iid, [])),
            ("full_raw", "Full SP-DETR-N raw", ds["det"]["acm", "inj", "raw"].get(iid, [])),
        ]
        plotted = {}
        for col, (method, title, detections) in enumerate(methods):
            stats = detection_stats(detections, gt) if detections is not None else None
            fired = fired_indices(arts, detections, gt) if detections is not None else None
            for zoom in (False, True):
                row = 2 * case_index + int(zoom)
                ax = axes[row, col]
                panel = chr(ord("a") + row * 5 + col)
                if not zoom:
                    if detections is None:
                        subtitle = f"SSDD {short_name(filename)}"
                    else:
                        subtitle = (f"Det.={stats['n_reported']}, FP={stats['n_fp']}, "
                                    f"fired={len(fired)}/{len(arts)}")
                    show_scene(ax, img, f"({panel}) {title}\n{subtitle}")
                else:
                    zoom_title = f"({panel}) {title} | ROI"
                    if detections is not None:
                        zoom_title += roi_score_suffix(variant, detections, roi)
                    show_scene(ax, img, zoom_title)
                if detections is None:
                    draw_roles(ax, gt, arts, labels=bool(zoom and variant == "guided"), lw=0.8)
                else:
                    draw_detections(ax, detections, gt, lw=1.05)
                    if zoom:
                        draw_roles(ax, gt, arts, draw_gt=False, lw=0.65)
                if zoom:
                    set_zoom(ax, roi)
                else:
                    draw_box(ax, roi, COLORS["roi"], lw=0.8, ls=(0, (3, 2)), zorder=10)
            if detections is not None:
                plotted[method] = [{"box_xyxy": d["xyxy"], "score": d["score"],
                                    "physical_overlap": bool(len(gt) and
                                        iou_one(d["xyxy"], gt).max() >= IOU_TP)}
                                   for d in detections if d["score"] >= CONF]
        exported.append({"dataset": "SSDD", "file": filename,
                         "condition": "controlled_injection", "roi_xyxy": roi,
                         "n_gt": len(gt), "n_artefacts": len(arts),
                         "stats": case["stats"], "fired": case["fired"],
                         "plotted_detections": plotted})
    fig.legend(handles=detection_legend(), loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Same-image mechanism ablation: injection alone is not equivalent to physical-role matching",
                 fontsize=15, y=0.994)
    fig.text(0.01, 0.008,
             "Raw outputs, confidence 0.3; no box-level score labels. Local ablations: RTX 3050; host/full: RTX 3080 Ti. Qualitative evidence only.",
             fontsize=9)
    save_figure(fig, "fig16_same_case_ablation", variant)
    write_json(DATA / "fig16_same_case_ablation.json", serializable(exported))
    rows = []
    for case in exported:
        for method in ("host", "injonly", "nopv", "full_raw"):
            rows.append([case["file"], method, case["stats"][method]["n_reported"],
                         case["stats"][method]["n_physical"], case["stats"][method]["n_fp"],
                         len(case["fired"][method]), case["n_artefacts"]])
    write_csv(DATA / "fig16_same_case_ablation.csv",
              ["file", "method", "detections", "physical_overlaps", "fp",
               "fired_artefacts", "total_artefacts"], rows)


def source_manifest(datasets: dict, selections: dict) -> dict:
    files = {Path(__file__).resolve()}
    selected_files = set()
    for name, ds in datasets.items():
        files.update({ds["inj"] / "_annotations.coco.json", ds["inj"] / "artefacts.json"})
        tag = "ssdd" if name == "SSDD" else "hrs"
        for model in ("base", "acm"):
            for condition in ("clean", "inj"):
                folder = EVAL / f"{model}_{tag}_{condition}"
                files.update({folder / "coco_results_test.json",
                              folder / "coco_results_test_nosuppress.json"})
        for kind in ("clean", "injection", "process", "heatmap"):
            rows = selections[name][kind]
            if isinstance(rows, dict):
                rows = [rows]
            for row in rows:
                selected_files.add((name, row["file"]))
        if name == "SSDD":
            for model in ("injonly", "nopv"):
                for condition in ("clean", "inj"):
                    files.add(LOCAL / f"abl_{model}_ssdd_{condition}" /
                              "coco_results_test_nosuppress.json")
            for row in selections[name]["ablation"][:1]:
                selected_files.add((name, row["file"]))
    for name, filename in sorted(selected_files):
        ds = datasets[name]
        files.update({image_path(ds, "clean", filename), image_path(ds, "inj", filename)})
    data_outputs = [p for p in sorted(DATA.glob("*")) if p.is_file() and p.name != "manifest.json"]
    return {
        "python": platform.python_version(), "matplotlib": matplotlib.__version__,
        "numpy": np.__version__, "font": "Times New Roman",
        "project_root": str(PROJECT), "confidence": CONF,
        "physical_iou": IOU_TP, "artefact_iou": IOU_ART,
        "heatmap_definition": "query-level clip(1-score_pv/score_raw,0,1); Gaussian spatial splats",
        "sources": [{"path": str(p.relative_to(PROJECT)), "sha256": sha256(p)}
                    for p in sorted(files)],
        "variants": list(VARIANTS), "adopted_variant": ADOPTED_VARIANT,
        "figure_outputs": [{"path": str(p.relative_to(OUT)), "sha256": sha256(p)}
                           for p in sorted(OUT.rglob("fig*")) if p.is_file()],
        "data_outputs": [{"path": p.name, "sha256": sha256(p)} for p in data_outputs],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true",
                        help="write deterministic case rankings without rendering")
    args = parser.parse_args()
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    datasets = {name: load_dataset(name) for name in ("SSDD", "HRSID")}
    selected = select_all(datasets)
    write_json(DATA / "candidate_rankings.json", serializable(selected["rankings"]))
    write_json(DATA / "selected_cases.json", serializable(selected["selections"]))
    for name, groups in selected["selections"].items():
        for kind, rows in groups.items():
            if isinstance(rows, dict):
                rows = [rows]
            print(f"{name} / {kind}")
            for row in rows:
                print(f"  {row['file']}  score={row['score']:.4f}")
    if args.select_only:
        return
    for variant in VARIANTS:
        figure_clean_gallery(datasets, selected["selections"], variant)
        figure_injected_gallery(datasets, selected["selections"], variant)
        figure_process(datasets, selected["selections"], variant)
        figure_query_heatmaps(datasets, selected["selections"], variant)
        figure_same_case_ablation(datasets, selected["selections"], variant)
    write_json(DATA / "manifest.json", source_manifest(datasets, selected["selections"]))
    print(f"Generated figures: {OUT}")
    print(f"Reproduction data and hashes: {DATA}")


if __name__ == "__main__":
    main()
