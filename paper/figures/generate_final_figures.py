#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble and regenerate the final, sequentially numbered manuscript figures.

The script writes into kimipaper/figures/final/ using the paper's final figure
numbers (fig01 ... fig17).  Every plotted number comes from saved experiment
artefacts; no detector is retrained and no metric is synthesised.  Existing
real-SAR and real-injection figures are copied byte-for-byte from their
generators.  Statistical result figures are redrawn in a unified Times New
Roman style, and two new comparison figures are produced:

  fig05_protocol_baseline_comparison  same-protocol host / SP-DETR-N comparison
  fig10_role_ablation                 enhanced component + lambda ablation

Run from any directory:
    python kimipaper/figures/generate_final_figures.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parent
CODE = ROOT / "code"
FINAL = HERE / "final"
DATA = HERE / "final_data"

EVAL = CODE / "remote_artifacts" / "eval_acm"
FPPI = CODE / "remote_artifacts" / "fppi_acm"
LOCAL_EVAL = CODE / "runs" / "eval_acm"
LOCAL_FPPI = CODE / "runs" / "fppi_acm"
SOTA_CSV = CODE / "runs" / "sota" / "sota_comparison.csv"
GT_TEST = CODE / "dataset_ssdd" / "test" / "_annotations.coco.json"
OFFSET_JSON = CODE / "runs" / "m0_offset_stats_m1" / "offsets_stats.json"

C = {
    "host": "#4C78A8",
    "sp": "#D62728",
    "no_pv": "#E9B949",
    "inj": "#9AA5B1",
    "clean": "#6BAED6",
    "ghost": "#F2B134",
    "sidelobe": "#9B6BD6",
    "physical": "#2A9D8F",
    "neutral": "#5B6770",
}

PDF_META = {
    "Title": "SP-DETR manuscript figure",
    "Author": "SP-DETR",
    "CreationDate": datetime(2026, 1, 1),
    "ModDate": datetime(2026, 1, 1),
}


def setup_style() -> None:
    names = {f.name for f in fm.fontManager.ttflist}
    if "Times New Roman" not in names:
        raise RuntimeError("Times New Roman is required but was not found")
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.unicode_minus": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "figure.facecolor": "white",
    })


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(fig, stem: str) -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    fig.savefig(FINAL / f"{stem}.png", dpi=320)
    fig.savefig(FINAL / f"{stem}.pdf", metadata=PDF_META)
    plt.close(fig)


def write_csv(name: str, header: list, rows) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def style_axis(ax, grid: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, alpha=0.22, linewidth=0.55, linestyle="-")
        ax.set_axisbelow(True)


@lru_cache(maxsize=None)
def map50_95(res_path: str, gt_path: str = str(GT_TEST)) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(gt_path)
    dets = [d for d in read_json(Path(res_path)) if d["score"] >= 0.05]
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return float(ev.stats[0])


def fppi(folder: Path) -> float:
    return float(read_json(Path(folder) / "summary.json")["subsets"]["all"]["FPPI"])


def fppi_subset(folder: Path, subset: str) -> float:
    return float(read_json(Path(folder) / "summary.json")["subsets"][subset]["FPPI"])


@lru_cache(maxsize=None)
def _land_v2_by_name() -> dict:
    raw = read_json(CODE / "runs" / "fppi" / "land_cache_v2.json")
    return {k.split("|", 1)[1]: float(v) for k, v in raw.items()}


def fppi_subset_v2(folder: Path, subset: str) -> float:
    """Regional FPPI under the canonical land-mask v2 split.

    The older per-image CSV files stored subset labels from an earlier mask
    version; this recomputes the near/offshore membership from the saved
    per-image FP counts and land_cache_v2, so every figure uses one split.
    """
    land = _land_v2_by_name()
    n = fp = 0
    rows = list(csv.DictReader((Path(folder) / "per_image.csv").open(encoding="utf-8-sig")))
    for r in rows:
        lf = land[r["file"]]
        reg = "near" if 0.01 <= lf <= 0.60 else ("off" if lf < 0.01 else "land_heavy")
        if reg == subset:
            n += 1
            fp += int(r["n_fp"])
    return fp / n if n else 0.0


def attr(folder: Path, tag: str) -> dict:
    return read_json(Path(folder) / f"attr_{tag}.json")["ghost_firing_rate"]


# ---------------------------------------------------------------- fig 01 ----
def figure_overview() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#F7F9FC", ec="#4C5B6B", ls="-", lw=1.0,
            title_color="#1F2933"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    facecolor=fc, edgecolor=ec, linewidth=lw,
                                    linestyle=ls, zorder=2))
        ax.text(x + w / 2, y + h * (0.66 if sub else 0.5), title, ha="center",
                va="center", fontsize=9.5, fontweight="bold", color=title_color, zorder=3)
        if sub:
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                    fontsize=8, color="#4A5560", zorder=3, linespacing=1.35)

    def arrow(p0, p1, color="#4C5B6B", ls="-", lw=1.3, rad=0.0, label=None, off=(0, 0)):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12,
                                     linewidth=lw, linestyle=ls, color=color,
                                     connectionstyle=f"arc3,rad={rad}", zorder=1))
        if label:
            ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], label,
                    ha="center", va="center", fontsize=7.5, color=color,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2}, zorder=4)

    box(1.5, 60, 18.5, 27, "SAR observation",
        "real clean image\n+ label-free controlled\nartefact injection")
    box(24.5, 60, 21.5, 27, "Replaceable host detector",
        "RF-DETR-N instance\nencoder + decoder queries\n(dashed = host boundary)",
        fc="#F4F4F4", ec="#7B8794", ls=(0, (4, 2)))
    box(50.5, 60, 23.5, 27, "Role-augmented matching",
        "ACM joint assignment\nphysical columns | artefact columns\nquery roles: phys / art / ∅",
        fc="#FFF7EC", ec="#C9822B")
    box(78.5, 60, 20, 27, "Reported physical set",
        "apparent score  s\nx physical validity  v\ns' = s · (1 - p_art)",
        fc="#EEF7F3", ec="#2A9D8F")

    box(50.5, 12, 23.5, 25, "Label-free artefact synthesis",
        "source ship -> ghost o1 / o2\nand sidelobe roles\ngeometry + role targets",
        fc="#FFFBF0", ec="#C9822B")
    box(24.5, 12, 21.5, 25, "Physical-validity head",
        "linear PV-head, 514 params\nlabel 0: physical query\nlabel 1: artefact query",
        fc="#FFF1F1", ec="#C0392B")

    arrow((20.3, 73.5), (24.2, 73.5))
    arrow((46.3, 73.5), (50.2, 73.5))
    arrow((74.3, 73.5), (78.2, 73.5))
    arrow((16.0, 59.5), (53.0, 37.5), color="#4C5B6B", ls="-", rad=0.12,
          label="clean responses / GT", off=(-9, 2))
    arrow((62.2, 37.5), (62.2, 59.5), color="#C9822B", ls=(0, (3, 2)),
          label="artefact columns", off=(9.5, 0))
    arrow((35.0, 59.5), (35.0, 37.5), color="#C0392B", ls=(0, (1.5, 2)),
          label="query features", off=(8.5, 0))
    arrow((52.0, 59.5), (42.0, 37.5), color="#C9822B", ls=(0, (3, 2)), rad=-0.15,
          label="role labels", off=(-5.5, -2))
    arrow((46.3, 27.0), (78.2, 67.0), color="#C0392B", ls=(0, (1.5, 2)), rad=-0.15,
          label="p_art", off=(0, -5))
    ax.text(50.0, 4.5,
            "Training-time supervision (ACM + PV loss) acts on queries; inference multiplies the "
            "apparent class score by one minus the predicted artefact probability.",
            ha="center", va="center", fontsize=7.8, color="#4A5560")
    save(fig, "fig01_overview")


# ---------------------------------------------------------------- fig 02 ----
def figure_acm_mechanism() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(4, 93, "Role-augmented target columns", fontsize=10, fontweight="bold")
    ax.text(4, 87, "Physical GT (N)", fontsize=8.5, color=C["physical"])
    ax.text(43, 87, "Artefact columns (M):  ghost o1/o2  and  sidelobe", fontsize=8.5, color="#B07A16")

    # target boxes
    for i, x in enumerate((8, 17, 26)):
        ax.add_patch(FancyBboxPatch((x, 71), 6.5, 8, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    facecolor="#E8F6F3", edgecolor=C["physical"], linewidth=1.1))
        ax.text(x + 3.25, 75, f"P{i+1}", ha="center", va="center", fontsize=8.2,
                color="#1D6F66")
    for i, x in enumerate((46, 55, 64, 73)):
        color = C["ghost"] if i < 3 else C["sidelobe"]
        ls = (0, (3, 2))
        ax.add_patch(FancyBboxPatch((x, 71), 6.5, 8, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    facecolor="#FFF8E8" if i < 3 else "#F7EEFF",
                                    edgecolor=color, linewidth=1.1, linestyle=ls))
        ax.text(x + 3.25, 75, f"A{i+1}", ha="center", va="center", fontsize=8.2,
                color="#8A5A00" if i < 3 else "#6B3FA0")

    ax.text(4, 57, "Decoder queries (top-k, N + M + background)", fontsize=10, fontweight="bold")
    qx = [4, 13, 22, 31, 40, 49, 58, 67]
    for i, x in enumerate(qx):
        ax.add_patch(FancyBboxPatch((x, 30), 7.2, 8, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    facecolor="#F4F6F9", edgecolor="#5B6770", linewidth=0.9))
        ax.text(x + 3.6, 34, f"q{i+1}", ha="center", va="center", fontsize=7.8)

    # assignment arrows
    pairs = [
        ((7.6, 38), (11.25, 71), C["physical"], "-", "physical cost"),
        ((16.6, 38), (20.25, 71), C["physical"], "-", None),
        ((25.6, 38), (29.25, 71), C["physical"], "-", None),
        ((34.6, 38), (49.25, 71), C["ghost"], (0, (2, 2)), "geometric cost only"),
        ((43.6, 38), (58.25, 71), C["ghost"], (0, (2, 2)), None),
        ((52.6, 38), (67.25, 71), C["ghost"], (0, (2, 2)), None),
        ((61.6, 38), (76.25, 71), C["sidelobe"], (0, (2, 2)), None),
    ]
    for p0, p1, color, ls, lab in pairs:
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-", linewidth=1.0,
                                     color=color, linestyle=ls, alpha=0.85, zorder=0))
        if lab:
            ax.text((p0[0] + p1[0]) / 2 - 1, (p0[1] + p1[1]) / 2 + 6, lab, fontsize=7.2,
                    color=color, ha="right")

    # formulas
    ax.add_patch(FancyBboxPatch((4, 10), 48, 13, boxstyle="round,pad=0.3,rounding_size=1",
                                facecolor="#F7F9FC", edgecolor="#CBD2D9"))
    ax.text(28, 19.3, r"$\mathcal{C}^{phys} = \mathcal{C}_{cls} + 5\|b_q-b_t\|_1 + 2(1-\mathrm{GIoU})$",
            ha="center", va="center", fontsize=9.2)
    ax.text(28, 14.0, r"$\mathcal{C}^{art} = \lambda_{art}\,[\,5\|b_q-b_a\|_1 + 2(1-\mathrm{GIoU})\,]$"
                      "   (no class term)", ha="center", va="center", fontsize=9.2)

    # role output panel
    ax.add_patch(FancyBboxPatch((78.5, 10), 20, 55, boxstyle="round,pad=0.35,rounding_size=1.2",
                                facecolor="#FAFBFC", edgecolor="#9AA5B1"))
    ax.text(88.5, 62.5, "Query role semantics", ha="center", va="center",
            fontsize=9.5, fontweight="bold")
    roles = [
        (48.0, "phys", "class + L1 + GIoU\nPV target = 0", "#E8F6F3", C["physical"]),
        (34.0, "art", "no box regression\nclass background term\nPV target = 1", "#FFF8E8", C["ghost"]),
        (18.0, "empty", "host background\nsupervision", "#F1F3F5", C["neutral"]),
    ]
    for y, name, desc, fc, ec in roles:
        ax.add_patch(FancyBboxPatch((81, y), 15, 11.5, boxstyle="round,pad=0.25,rounding_size=0.9",
                                    facecolor=fc, edgecolor=ec, linewidth=1.0))
        ax.text(83.0, y + 8.2, name, fontsize=8.6, fontweight="bold", color=ec, va="center")
        ax.text(88.5, y + 4.4, desc, fontsize=6.9, ha="center", va="center",
                color="#37424C", linespacing=1.25)

    ax.text(26.5, 3.5, "One-to-one physical matching is preserved: each physical GT takes at most one "
                       "physical query; copied responses are assigned to separate artefact columns.",
            ha="center", va="center", fontsize=7.6, color="#4A5560")
    save(fig, "fig02_acm_mechanism")


# ---------------------------------------------------------------- fig 04 ----
def figure_offsets() -> None:
    d = read_json(OFFSET_JSON)
    layers = [("transformer.decoder.layers.0.cross_attn", "Decoder layer 0"),
              ("transformer.decoder.layers.1.cross_attn", "Decoder layer 1")]
    rows = []
    for key, label in layers:
        for domain in ("coco", "ssdd"):
            s = d["modules"][domain][key]
            rows.append([label, domain.upper(), s["n_samples"], s["mean_abs"], s["std"],
                         s["p50_abs"], s["p90_abs"], s["p99_abs"],
                         s["collapse_ratio_le1px"], s["frac_le0_5px"]])
    write_csv("fig04_offset_distribution.csv",
              ["layer", "domain", "n_samples", "mean_abs", "std", "p50_abs", "p90_abs",
               "p99_abs", "frac_le_1px", "frac_le_0_5px"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    x = np.arange(len(layers))
    w = 0.34
    for j, (domain, color, label) in enumerate((("coco", C["host"], "COCO val2017"),
                                                 ("ssdd", C["sp"], "SSDD test"))):
        vals = [100 * d["modules"][domain][k]["collapse_ratio_le1px"] for k, _ in layers]
        bars = axes[0].bar(x + (j - 0.5) * w, vals, w, color=color, label=label,
                           edgecolor="white", linewidth=0.6)
        axes[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5)
    axes[0].set_xticks(x, [lab for _, lab in layers])
    axes[0].set_ylabel(r"Offset components with $|offset| \leq 1$ px (%)")
    axes[0].set_ylim(0, 70)
    axes[0].set_title("(a) Concentration of sampling offsets")
    axes[0].legend(frameon=False, loc="upper right")
    style_axis(axes[0])

    qs = ["p50_abs", "p90_abs", "p99_abs"]
    qlab = ["p50", "p90", "p99"]
    xx = np.arange(len(qs))
    for key, lay in layers:
        for domain, color, ls in (("coco", C["host"], "-"), ("ssdd", C["sp"], "--")):
            vals = [d["modules"][domain][key][q] for q in qs]
            tag = "L0" if "layers.0" in key else "L1"
            axes[1].plot(xx, vals, marker="o", markersize=4, linewidth=1.1,
                         linestyle=ls, color=color,
                         label=f"{domain.upper()} {tag}")
    axes[1].set_xticks(xx, qlab)
    axes[1].set_xlabel("Offset magnitude quantile")
    axes[1].set_ylabel(r"$|offset|$ (feature-grid px)")
    axes[1].set_title("(b) Tail behaviour across decoder layers")
    axes[1].legend(frameon=False, ncol=2, fontsize=7.2)
    style_axis(axes[1])
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig04_offset_distribution")


# ---------------------------------------------------------------- fig 05 ----
def figure_protocol_baseline() -> None:
    seeds = [
        ("13", EVAL / "base_main", EVAL / "acm_main"),
        ("23", LOCAL_EVAL / "base_s23_main", LOCAL_EVAL / "acm_s23_main"),
        ("7", LOCAL_EVAL / "base_s7_main", LOCAL_EVAL / "acm_s7_main"),
    ]
    rows = []
    host_m, sp_m = [], []
    for seed, host_dir, sp_dir in seeds:
        hm = map50_95(str(host_dir / "coco_results_test_nosuppress.json"))
        sm = map50_95(str(sp_dir / "coco_results_test.json"))
        host_m.append(hm)
        sp_m.append(sm)
        rows.append([seed, hm, sm, 100 * (sm - hm)])
    write_csv("fig05_protocol_baseline_map.csv",
              ["seed", "host_map50_95", "sp_detr_map50_95", "paired_diff_pp"], rows)

    ssdd_clean = [fppi(FPPI / "full_base_clean"), fppi(FPPI / "full_acm_clean")]
    ssdd_inj = [fppi(FPPI / "full_base_inj"), fppi(FPPI / "full_acm_inj")]
    hrs_clean = [fppi(FPPI / "hrs_base_clean"), fppi(FPPI / "hrs_acm_clean")]
    hrs_inj = [fppi(FPPI / "hrs_base_inj"), fppi(FPPI / "hrs_acm_inj")]
    a_ssdd = attr(EVAL, "ssdd_base"), attr(EVAL, "ssdd_acm")
    a_hrs = attr(EVAL, "hrs_base"), attr(EVAL, "hrs_acm")

    write_csv("fig05_protocol_baseline_fppi_firing.csv",
              ["dataset", "condition", "host_fppi", "sp_detr_fppi",
               "host_firing", "sp_detr_firing"],
              [["SSDD", "clean", ssdd_clean[0], ssdd_clean[1], "", ""],
               ["SSDD", "injected", ssdd_inj[0], ssdd_inj[1],
                a_ssdd[0]["ALL"]["rate"], a_ssdd[1]["ALL"]["rate"]],
               ["HRSID (zero-shot)", "clean", hrs_clean[0], hrs_clean[1], "", ""],
               ["HRSID (zero-shot)", "injected", hrs_inj[0], hrs_inj[1],
                a_hrs[0]["ALL"]["rate"], a_hrs[1]["ALL"]["rate"]]])

    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.5))
    # (a) paired seed mAP
    ax = axes[0, 0]
    x = np.arange(len(seeds))
    for i in range(len(seeds)):
        ax.plot([x[i], x[i]], [host_m[i], sp_m[i]], color="#B0B7BF", lw=1.4, zorder=1)
    ax.scatter(x - 0.08, host_m, s=46, color=C["host"], label="Host (RF-DETR-Nano)", zorder=3)
    ax.scatter(x + 0.08, sp_m, s=46, marker="D", color=C["sp"],
               label="SP-DETR-N (PV suppressed)", zorder=3)
    for i in range(len(seeds)):
        ax.annotate(f"{host_m[i]:.3f}", (x[i] - 0.08, host_m[i]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=7.2, color=C["host"])
        ax.annotate(f"{sp_m[i]:.3f}", (x[i] + 0.08, sp_m[i]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=7.2, color=C["sp"])
    ax.set_xticks(x, [f"seed {s}" for s, _, _ in seeds])
    ax.set_ylabel(r"SSDD test mAP$_{50:95}$")
    ax.set_ylim(0.585, 0.655)
    ax.set_title("(a) Paired multi-seed accuracy (same protocol)")
    ax.legend(frameon=False, loc="lower left")
    style_axis(ax)

    # (b) SSDD FPPI
    ax = axes[0, 1]
    xx = np.arange(2)
    w = 0.32
    b1 = ax.bar(xx - w / 2, [ssdd_clean[0], ssdd_inj[0]], w, color=C["host"],
                label="Host reference")
    b2 = ax.bar(xx + w / 2, [ssdd_clean[1], ssdd_inj[1]], w, color=C["sp"],
                label="SP-DETR-N")
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.5)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.5)
    ax.set_xticks(xx, ["Clean", "Injected"])
    ax.set_ylabel("FPPI (confidence = 0.3)")
    ax.set_ylim(0, 2.35)
    ax.set_title("(b) SSDD false positives per image")
    ax.legend(frameon=False)
    style_axis(ax)

    # (c) HRSID zero-shot FPPI
    ax = axes[1, 0]
    b1 = ax.bar(xx - w / 2, [hrs_clean[0], hrs_inj[0]], w, color=C["host"],
                label="Host reference")
    b2 = ax.bar(xx + w / 2, [hrs_clean[1], hrs_inj[1]], w, color=C["sp"],
                label="SP-DETR-N")
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.5)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.5)
    ax.set_xticks(xx, ["Clean", "Injected"])
    ax.set_ylabel("FPPI (confidence = 0.3)")
    ax.set_ylim(0, 1.34)
    ax.set_title("(c) HRSID zero-shot false positives per image")
    ax.legend(frameon=False)
    style_axis(ax)

    # (d) firing rate
    ax = axes[1, 1]
    xx = np.arange(2)
    hv = [100 * a_ssdd[0]["ALL"]["rate"], 100 * a_hrs[0]["ALL"]["rate"]]
    sv = [100 * a_ssdd[1]["ALL"]["rate"], 100 * a_hrs[1]["ALL"]["rate"]]
    b1 = ax.bar(xx - w / 2, hv, w, color=C["host"], label="Host reference")
    b2 = ax.bar(xx + w / 2, sv, w, color=C["sp"], label="SP-DETR-N")
    ax.bar_label(b1, labels=[f'{hv[0]:.1f}%  ({a_ssdd[0]["ALL"]["fired"]}/169)',
                             f'{hv[1]:.1f}%  ({a_hrs[0]["ALL"]["fired"]}/529)'],
                 padding=2, fontsize=7.2)
    ax.bar_label(b2, labels=[f'{sv[0]:.1f}%  ({a_ssdd[1]["ALL"]["fired"]}/169)',
                             f'{sv[1]:.1f}%  ({a_hrs[1]["ALL"]["fired"]}/529)'],
                 padding=2, fontsize=7.2)
    ax.set_xticks(xx, ["SSDD-injected", "HRSID-injected\n(zero-shot)"])
    ax.set_ylabel("Artefact firing rate (%)")
    ax.set_ylim(0, 24)
    ax.set_title("(d) Artefact firing rate (conf = 0.3)")
    ax.legend(frameon=False)
    style_axis(ax)

    # (e) and (f) same-protocol external detector baselines (reproduced in this work)
    ext_rows = []
    if SOTA_CSV.exists():
        with open(SOTA_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("test_map50_95") and r.get("params_m") and r.get("ssdd_inj_fppi"):
                    ext_rows.append(r)
    write_csv("fig05_external_baselines.csv",
              ["method", "family", "params_m", "test_map50_95", "ssdd_clean_fppi",
               "ssdd_inj_fppi", "hrsid_clean_fppi", "hrsid_inj_fppi",
               "ssdd_firing_pct", "hrsid_firing_pct", "source"],
              [[r["method"], r["family"], r["params_m"], r["test_map50_95"],
                r["ssdd_clean_fppi"], r["ssdd_inj_fppi"], r["hrsid_clean_fppi"],
                r["hrsid_inj_fppi"], r["ssdd_firing_pct"], r["hrsid_firing_pct"],
                r["source"]] for r in ext_rows])

    def ext_style(name: str):
        if name.startswith("Host"):
            return C["host"], "o", "Host (RF-DETR-N)"
        if name.startswith("SP-DETR"):
            return C["sp"], "D", "SP-DETR-N (PV)"
        if name.startswith("D-FINE"):
            return "#D1495B", "^", "D-FINE"
        if "RT-DETR-l (512)" in name:
            return "#B39BC8", "s", "RT-DETR-l (512)"
        if "RT-DETR" in name:
            return "#7B61A8", "s", "RT-DETR"
        return "#2A9D8F", "o", "YOLO"

    ax = axes[2, 0]
    offsets = {
        "Host (RF-DETR-N)": (-8, 6, "right"),
        "SP-DETR-N (PV)": (-8, 4, "right"),
        "YOLO11n": (7, 4, "left"),
        "YOLOv8s": (7, -12, "left"),
        "YOLO11s": (-7, -14, "right"),
        "YOLO26s": (7, 7, "left"),
        "YOLOv12s": (7, -9, "left"),
        "YOLOv13s": (-7, -11, "right"),
        "RT-DETR-l": (7, -12, "left"),
        "D-FINE-S": (7, 5, "left"),
        "RT-DETR-l (512)": (7, 6, "left"),
    }
    for r in ext_rows:
        name = r["method"]
        x, y = float(r["params_m"]), float(r["test_map50_95"])
        col, mk, lab = ext_style(name)
        ax.scatter([x], [y], s=58 if name.startswith(("Host", "SP-DETR")) else 44,
                   marker=mk, color=col, edgecolor="white", linewidth=0.5,
                   zorder=3, label=lab)
        dx, dy, ha = offsets.get(name, (7, 5, "left"))
        ax.annotate(f"{name}\n{y:.3f}", (x, y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.9, color=col,
                    ha=ha, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(2.0, 48)
    ax.set_xticks([2.5, 5, 10, 20, 40])
    ax.set_xticklabels(["2.5", "5", "10", "20", "40"])
    ax.set_ylim(0.555, 0.700)
    ax.set_xlabel("Parameters (M, log scale)")
    ax.set_ylabel(r"SSDD test mAP$_{50:95}$")
    ax.set_title("(e) Same-protocol baselines: accuracy vs. size")
    style_axis(ax)
    ax.grid(True, which="major", axis="both", color="#E3E7ED", lw=0.5, zorder=0)

    ax = axes[2, 1]
    names = [r["method"] for r in ext_rows]
    inj_vals = [float(r["ssdd_inj_fppi"]) for r in ext_rows]
    colors = [ext_style(n)[0] for n in names]
    yy = np.arange(len(names))
    bars = ax.barh(yy, inj_vals, height=0.62, color=colors)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in inj_vals], padding=3, fontsize=7.4)
    ax.set_yticks(yy, names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(inj_vals) * 1.18)
    ax.set_xlabel("SSDD injected FPPI (confidence = 0.3)")
    ax.set_title("(f) Artefact-injected false positives")
    style_axis(ax)

    fig.text(0.5, 0.006,
             "Protocol boundary: all values are produced by this work's unified offline evaluator on the same "
             "SSDD test split (46 images) and HRSID-200 zero-shot set.\n"
             "Host/SP-DETR-N are reference rows; external detectors are retrained on the same split from COCO "
             "weights and evaluated from saved JSON. No cross-paper number is mixed.",
             ha="center", va="bottom", fontsize=7.4, color="#4A5560")
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=2.0, w_pad=2.2)
    save(fig, "fig05_protocol_baseline_comparison")


# ---------------------------------------------------------------- fig 07 ----
def figure_cross_domain() -> None:
    host_clean, host_inj = FPPI / "hrs_base_clean", FPPI / "hrs_base_inj"
    no_clean, no_inj = FPPI / "hrs_acm_clean_nosup", FPPI / "hrs_acm_inj_nosup"
    sp_clean, sp_inj = FPPI / "hrs_acm_clean", FPPI / "hrs_acm_inj"

    regions = [("Nearshore, clean", "near", host_clean, sp_clean),
               ("Nearshore, injected", "near", host_inj, sp_inj),
               ("Offshore, clean", "off", host_clean, sp_clean),
               ("Offshore, injected", "off", host_inj, sp_inj)]
    rows = []
    for label, subset, h, s in regions:
        rows.append([label, round(fppi_subset_v2(h, subset), 4), round(fppi_subset_v2(s, subset), 4)])
    write_csv("fig07_cross_domain_regions.csv",
              ["condition", "host_fppi", "sp_detr_fppi"], rows)

    methods = ["Host", "SP-DETR-N\nwithout PV", "SP-DETR-N\nwith PV"]
    clean_vals = [fppi(host_clean), fppi(no_clean), fppi(sp_clean)]
    inj_vals = [fppi(host_inj), fppi(no_inj), fppi(sp_inj)]
    recalls = [read_json(host_clean / "summary.json")["gt_recall_proxy"],
               read_json(no_clean / "summary.json")["gt_recall_proxy"],
               read_json(sp_clean / "summary.json")["gt_recall_proxy"]]
    write_csv("fig07_cross_domain_overall.csv",
              ["method", "clean_fppi", "injected_fppi", "clean_recall_proxy"],
              [[m.replace("\n", " "), c, i, r] for m, c, i, r in
               zip(methods, clean_vals, inj_vals, recalls)])

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.8))

    # (a) region paired lollipop
    ax = axes[0]
    y = np.arange(len(regions))[::-1]
    hv = [r[1] for r in rows]
    sv = [r[2] for r in rows]
    for yi, h, s in zip(y, hv, sv):
        ax.plot([h, s], [yi, yi], color="#B0B7BF", lw=1.5, zorder=1)
    ax.scatter(hv, y, s=44, color=C["host"], label="Host", zorder=3)
    ax.scatter(sv, y, s=44, marker="D", color=C["sp"], label="SP-DETR-N", zorder=3)
    for yi, h, s in zip(y, hv, sv):
        ax.annotate(f"{h:.3f}", (h, yi), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7.0, color=C["host"])
        ax.annotate(f"{s:.3f}", (s, yi), xytext=(0, -13), textcoords="offset points",
                    ha="center", fontsize=7.0, color=C["sp"])
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("FPPI (confidence = 0.3)")
    ax.set_xlim(-0.05, max(hv) * 1.18)
    ax.set_title("(a) HRSID near/offshore false alarms")
    ax.legend(frameon=False, loc="lower right")
    style_axis(ax, grid="x")

    # (b) overall zero-shot FPPI
    ax = axes[1]
    xx = np.arange(3)
    w = 0.36
    b1 = ax.bar(xx - w / 2, clean_vals, w, color=C["clean"], label="Clean")
    b2 = ax.bar(xx + w / 2, inj_vals, w, color=C["sp"], label="Injected")
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.2)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.2)
    ax.set_xticks(xx, methods)
    ax.set_ylabel("FPPI (confidence = 0.3)")
    ax.set_ylim(0, 1.34)
    ax.set_title("(b) Zero-shot false-alarm decomposition")
    ax.legend(frameon=False)
    style_axis(ax)

    # (c) recall proxy
    ax = axes[2]
    xx = np.arange(3)
    colors = [C["host"], C["no_pv"], C["sp"]]
    ax.vlines(xx, 0.48, recalls, colors=colors, lw=1.6)
    ax.scatter(xx, recalls, s=52, color=colors, zorder=3)
    for i, r in enumerate(recalls):
        ax.annotate(f"{r:.4f}", (i, r), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7.6)
    ax.set_xticks(xx, methods)
    ax.set_ylim(0.48, 0.56)
    ax.set_ylabel("Clean GT recall proxy")
    ax.set_title("(c) Reported recall cost")
    ax.annotate("", xy=(1, recalls[1] + 0.001), xytext=(0, recalls[0] - 0.001),
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#666666"})
    ax.text(0.5, 0.518, "training side: -3.93 pp", ha="center", fontsize=7.2, color="#444444")
    ax.annotate("PV: -0.16 pp", xy=(2, recalls[2]), xytext=(1.55, 0.493),
                fontsize=7.2, color="#444444",
                arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#666666"})
    style_axis(ax)

    fig.tight_layout(w_pad=2.0)
    save(fig, "fig07_cross_domain_tradeoff")


# ---------------------------------------------------------------- fig 08 ----
def figure_fppi_recall() -> None:
    src = HERE / "fig4_fppi_recall_points.csv"
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    DATA.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, DATA / "fig08_fppi_recall_points.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    panels = [
        ("SSDD-injected", "Host (RF-DETR-Nano)", "SP-DETR-N"),
        ("HRSID-injected (zero-shot)", "Host (RF-DETR-Nano)", "SP-DETR-N"),
    ]
    for ax, (dataset, host_name, sp_name) in zip(axes, panels):
        for name, color, ls in ((host_name, C["host"], "-"), (sp_name, C["sp"], "-")):
            rs = [r for r in rows if r["dataset"] == dataset and r["method"] == name]
            fppi_v = np.array([float(r["fppi"]) for r in rs])
            recall_v = np.array([float(r["recall"]) for r in rs])
            mask = fppi_v > 0
            ax.plot(fppi_v[mask], recall_v[mask], color=color, lw=2.0, linestyle=ls,
                    label=name)
            at3 = min(rs, key=lambda r: abs(float(r["conf"]) - 0.30))
            fx, ry = float(at3["fppi"]), float(at3["recall"])
            ax.scatter([fx], [ry], s=30, color=color, edgecolor="white", linewidth=0.7, zorder=4)
        ax.set_xscale("log")
        ax.set_xlabel("False positives per image (FPPI)")
        ax.set_ylabel("Recall (IoU ≥ 0.5)")
        ax.set_ylim(-0.02, 1.03)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(f"({'a' if dataset.startswith('SSDD') else 'b'}) {dataset}")
        ax.grid(True, which="major", ls=":", lw=0.55, alpha=0.45)
        ax.grid(True, which="minor", ls=":", lw=0.35, alpha=0.20)
        ax.legend(loc="lower right", frameon=False)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig08_fppi_recall")


# ---------------------------------------------------------------- fig 09 ----
def figure_gain_decomposition() -> None:
    specs = [
        ("SSDD test mAP$_{50:95}$", [r"mAP$_{50:95}$"],
         [map50_95(str(EVAL / "base_main/coco_results_test_nosuppress.json")),
          map50_95(str(EVAL / "acm_main/coco_results_test_nosuppress.json")),
          map50_95(str(EVAL / "acm_main/coco_results_test.json"))], "{:.3f}"),
        ("FPPI at SSDD-injected", [""],
         [fppi(FPPI / "full_base_inj"), fppi(FPPI / "full_acm_inj_nosup"),
          fppi(FPPI / "full_acm_inj")], "{:.3f}"),
        ("FPPI at HRSID-injected (zero-shot)", [""],
         [fppi(FPPI / "hrs_base_inj"), fppi(FPPI / "hrs_acm_inj_nosup"),
          fppi(FPPI / "hrs_acm_inj")], "{:.3f}"),
    ]
    labels = ["Host\nreference", "SP-DETR-N\n(no PV multiplier)", "SP-DETR-N\n(with PV)"]
    colors = [C["host"], C["no_pv"], C["sp"]]
    rows = []
    for name, _, vals, _ in specs:
        rows.append([name, *vals, vals[1] - vals[0], vals[2] - vals[1]])
    write_csv("fig09_gain_decomposition.csv",
              ["metric", "host", "sp_no_pv", "sp_with_pv", "train_side_delta", "pv_delta"],
              rows)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    ypos = np.array([2.0, 1.0, 0.0])
    for ax, (title, _, vals, fmt) in zip(axes, specs):
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 0.45, 0.006 if hi < 2 else 0.05)
        ax.set_xlim(max(0.0, lo - pad), hi + pad * 1.6)
        for yi, v, c in zip(ypos, vals, colors):
            ax.hlines(yi, max(0.0, lo - pad), v, color=c, lw=1.4, alpha=0.75)
            ax.scatter([v], [yi], s=50, color=c, zorder=3)
            ax.annotate(fmt.format(v), (v, yi), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=c)
        d1 = vals[1] - vals[0]
        ax.annotate(("+" if d1 >= 0 else "") + fmt.format(d1),
                    xy=((vals[0] + vals[1]) / 2, 1.5), ha="center", fontsize=7.2,
                    color="#4A5560")
        d2 = vals[2] - vals[1]
        ax.annotate(("+" if d2 >= 0 else "") + fmt.format(d2) if abs(d2) > 1e-9 else "0.000",
                    xy=((vals[1] + vals[2]) / 2, 0.5), ha="center", fontsize=7.2,
                    color="#4A5560")
        ax.set_yticks(ypos, labels if ax is axes[0] else ["", "", ""])
        ax.set_xlabel("Value (axis zoomed to the three evaluated points)")
        ax.set_title(title)
        ax.set_ylim(-0.55, 2.55)
        style_axis(ax, grid="x")

    fig.tight_layout(w_pad=2.0)
    save(fig, "fig09_gain_decomposition")


# ---------------------------------------------------------------- fig 10 ----
def figure_role_ablation() -> None:
    # Core configurations (all seed 13, SSDD test = 46 images)
    configs = [
        ("Host\nreference", C["host"]),
        ("Injection\nonly", C["inj"]),
        ("Role\nmatching", C["no_pv"]),
        ("SP-DETR-N\n(no PV)", "#F0C36D"),
        ("SP-DETR-N\n(with PV)", C["sp"]),
    ]
    map_host = map50_95(str(EVAL / "base_main/coco_results_test_nosuppress.json"))
    map_inj = map50_95(str(LOCAL_EVAL / "abl_injonly_main/coco_results_test_nosuppress.json"))
    map_nopv = map50_95(str(LOCAL_EVAL / "abl_nopv_main/coco_results_test_nosuppress.json"))
    map_sp_nopv = map50_95(str(EVAL / "acm_main/coco_results_test_nosuppress.json"))
    map_sp_pv = map50_95(str(EVAL / "acm_main/coco_results_test.json"))
    maps = [map_host, map_inj, map_nopv, map_sp_nopv, map_sp_pv]
    inj_fppi = [fppi(FPPI / "full_base_inj"), fppi(LOCAL_FPPI / "abl_injonly_inj_nosup"),
                fppi(LOCAL_FPPI / "abl_nopv_inj_nosup"), fppi(FPPI / "full_acm_inj_nosup"),
                fppi(FPPI / "full_acm_inj")]
    clean_fppi = [fppi(FPPI / "full_base_clean"), fppi(LOCAL_FPPI / "abl_injonly_clean_nosup"),
                  fppi(LOCAL_FPPI / "abl_nopv_clean_nosup"), fppi(FPPI / "full_acm_clean_nosup"),
                  fppi(FPPI / "full_acm_clean")]
    fire = [100 * attr(EVAL, "ssdd_base")["ALL"]["rate"],
            100 * attr(LOCAL_EVAL, "abl_injonly_nosup")["ALL"]["rate"],
            100 * attr(LOCAL_EVAL, "abl_nopv_nosup")["ALL"]["rate"],
            100 * attr(LOCAL_EVAL, "acm_nosup")["ALL"]["rate"],
            100 * attr(EVAL, "ssdd_acm")["ALL"]["rate"]]
    write_csv("fig10_core_ablation.csv",
              ["configuration", "test_map50_95", "injected_fppi", "clean_fppi",
               "firing_percent"],
              [[c[0].replace("\n", " "), m, i, cl, f] for c, m, i, cl, f in
               zip(configs, maps, inj_fppi, clean_fppi, fire)])

    # Lambda sweep (saved local seed-13 runs)
    lam_values = [0.5, 1.0, 2.0]
    lam_map_nosup = [map50_95(str(LOCAL_EVAL / "abl_lam05_main/coco_results_test_nosuppress.json")),
                     map_sp_nopv,
                     map50_95(str(LOCAL_EVAL / "abl_lam20_main/coco_results_test_nosuppress.json"))]
    lam_map_sup = [map50_95(str(LOCAL_EVAL / "abl_lam05_main/coco_results_test.json")),
                   map_sp_pv,
                   map50_95(str(LOCAL_EVAL / "abl_lam20_main/coco_results_test.json"))]
    lam_inj_nosup = [fppi(LOCAL_FPPI / "abl_lam05_inj_nosup"), fppi(FPPI / "full_acm_inj_nosup"),
                     fppi(LOCAL_FPPI / "abl_lam20_inj_nosup")]
    lam_inj_sup = [fppi(LOCAL_FPPI / "abl_lam05_inj_sup"), fppi(FPPI / "full_acm_inj"),
                   fppi(LOCAL_FPPI / "abl_lam20_inj_sup")]
    lam_clean_nosup = [fppi(LOCAL_FPPI / "abl_lam05_clean_nosup"),
                       fppi(FPPI / "full_acm_clean_nosup"),
                       fppi(LOCAL_FPPI / "abl_lam20_clean_nosup")]
    lam_clean_sup = [fppi(LOCAL_FPPI / "abl_lam05_clean_sup"), fppi(FPPI / "full_acm_clean"),
                     fppi(LOCAL_FPPI / "abl_lam20_clean_sup")]
    write_csv("fig10_lambda_sensitivity.csv",
              ["lambda_art", "map_no_pv", "map_with_pv", "inj_fppi_no_pv", "inj_fppi_with_pv",
               "clean_fppi_no_pv", "clean_fppi_with_pv"],
              [[l, a, b, c, d, e, f] for l, a, b, c, d, e, f in
               zip(lam_values, lam_map_nosup, lam_map_sup, lam_inj_nosup, lam_inj_sup,
                   lam_clean_nosup, lam_clean_sup)])

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6))
    x = np.arange(5)

    # (a) mAP (lollipop with an explicitly zoomed axis)
    ax = axes[0, 0]
    ax.vlines(x, 0.56, maps, color=[c for _, c in configs], lw=1.6)
    ax.scatter(x, maps, s=54, color=[c for _, c in configs], zorder=3)
    for xi, v in zip(x, maps):
        ax.annotate(f"{v:.3f}", (xi, v), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7.8)
    ax.set_xticks(x, [c[0] for c in configs], fontsize=7.6)
    ax.set_ylim(0.56, 0.655)
    ax.set_ylabel(r"SSDD test mAP$_{50:95}$ (axis starts at 0.56)")
    ax.set_title("(a) Accuracy under component ablation")
    style_axis(ax)

    # (b) FPPI
    ax = axes[0, 1]
    w = 0.36
    b1 = ax.bar(x - w / 2, inj_fppi, w, color=C["sp"], label="Injected FPPI")
    b2 = ax.bar(x + w / 2, clean_fppi, w, color=C["clean"], label="Clean FPPI")
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.0)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.0)
    ax.set_xticks(x, [c[0] for c in configs], fontsize=7.6)
    ax.set_ylim(0, 2.35)
    ax.set_ylabel("False positives per image")
    ax.set_title("(b) False-alarm decomposition")
    ax.legend(frameon=False)
    style_axis(ax)

    # (c) firing
    ax = axes[1, 0]
    bars = ax.bar(x, fire, 0.62, color=[c for _, c in configs], edgecolor="white", linewidth=0.6)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.6)
    ax.set_xticks(x, [c[0] for c in configs], fontsize=7.6)
    ax.set_ylim(0, 16)
    ax.set_ylabel("Artefact firing rate (%)")
    ax.set_title("(c) Ghost firing rate (conf = 0.3)")
    ax.annotate("same pixel injection,\nlower local hit rate", xy=(2.5, 8.0),
                ha="center", fontsize=7.4, color="#4A5560")
    ax.annotate("", xy=(1.15, 4.7), xytext=(2.85, 2.4),
                arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#5B6770"})
    style_axis(ax)

    # (d) lambda sensitivity
    ax = axes[1, 1]
    xx = np.arange(3)
    w = 0.34
    b1 = ax.bar(xx - w / 2, lam_inj_nosup, w, color=C["no_pv"], label="No PV multiplier")
    b2 = ax.bar(xx + w / 2, lam_inj_sup, w, color=C["sp"], label="With PV multiplier")
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.2)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.2)
    for i in range(3):
        ax.text(xx[i], max(lam_inj_nosup[i], lam_inj_sup[i]) + 0.095,
                f"mAP {lam_map_nosup[i]:.3f} / {lam_map_sup[i]:.3f}",
                ha="center", fontsize=6.9, color="#37424C")
    ax.set_xticks(xx, [r"$\lambda_{art}=0.5$", r"$\lambda_{art}=1.0$ (reference)",
                       r"$\lambda_{art}=2.0$"])
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Injected FPPI")
    ax.set_title(r"(d) $\lambda_{art}$ sweep on SSDD-injected")
    ax.legend(frameon=False, loc="upper right")
    style_axis(ax)

    fig.text(0.5, 0.006,
             "All rows use seed 13 and SSDD test (46 images). Injection-only, role-matching and λ≠1 rows were "
             "trained on an RTX 3050; host/full SP-DETR-N reference rows on an RTX 3080 Ti.\n"
             "Cross-device gaps are descriptive; the controlled comparisons are same-device component and λ rows.",
             ha="center", va="bottom", fontsize=7.2, color="#4A5560")
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=2.1, w_pad=2.2)
    save(fig, "fig10_role_ablation")


# ---------------------------------------------------------------- fig 11 ----
def figure_firing_types() -> None:
    types = [("ghost_o1", "1st-order ghost"), ("ghost_o2", "2nd-order ghost"),
             ("sidelobe", "Sidelobe")]
    a_ssdd = attr(EVAL, "ssdd_base"), attr(EVAL, "ssdd_acm")
    a_hrs = attr(EVAL, "hrs_base"), attr(EVAL, "hrs_acm")
    rows = []
    for ds_name, pair in (("SSDD", a_ssdd), ("HRSID", a_hrs)):
        for key, lab in types:
            rows.append([ds_name, key, pair[0][key]["fired"], pair[0][key]["total"],
                         pair[0][key]["rate"], pair[1][key]["fired"], pair[1][key]["total"],
                         pair[1][key]["rate"]])
    write_csv("fig11_firing_by_type.csv",
              ["dataset", "artefact_type", "host_fired", "total", "host_rate",
               "sp_fired", "sp_total", "sp_rate"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), sharey=True)
    panels = [("(a) SSDD-injected", a_ssdd), ("(b) HRSID-injected (zero-shot)", a_hrs)]
    w = 0.34
    xx = np.arange(len(types))
    for ax, (title, (b, a)) in zip(axes, panels):
        hv = [100 * b[k]["rate"] for k, _ in types]
        sv = [100 * a[k]["rate"] for k, _ in types]
        b1 = ax.bar(xx - w / 2, hv, w, color=C["host"], label="Host reference")
        b2 = ax.bar(xx + w / 2, sv, w, color=C["sp"], label="SP-DETR-N")
        ax.bar_label(b1, labels=[f'{b[k]["fired"]}/{b[k]["total"]}' for k, _ in types],
                     padding=2, fontsize=7.2)
        ax.bar_label(b2, labels=[f'{a[k]["fired"]}/{a[k]["total"]}' for k, _ in types],
                     padding=2, fontsize=7.2)
        ax.set_xticks(xx, [lab for _, lab in types])
        ax.set_title(title)
        ax.set_ylim(0, 56)
        style_axis(ax)
    axes[0].set_ylabel("Artefact firing rate (%)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig11_firing_by_type")


# ------------------------------------------------------------- copy/convert --
def copy_pair(src_stem: Path, dst_stem: str) -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".pdf"):
        src = src_stem.with_suffix(ext)
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copyfile(src, FINAL / f"{dst_stem}{ext}")


def build_qualitative_composite() -> None:
    """Stack the five saved real case rows (no synthetic pixels) into one figure."""
    srcs = [HERE / f"fig5_qualitative_case{i}.png" for i in range(1, 6)]
    imgs = [Image.open(p).convert("RGB") for p in srcs]
    gap = 16
    width = max(im.width for im in imgs)
    height = sum(im.height for im in imgs) + gap * (len(imgs) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    y = 0
    for im in imgs:
        x = (width - im.width) // 2
        canvas.paste(im, (x, y))
        y += im.height + gap
    png = FINAL / "fig12_qualitative.png"
    canvas.save(png)
    canvas.save(FINAL / "fig12_qualitative.pdf", "PDF", resolution=320.0)


def copy_existing_assets() -> None:
    copy_pair(PAPER / "experiment_figures/output/fig08_observation_role_process",
              "fig03_observation_role_process")
    copy_pair(PAPER / "experiment_figures/output/fig09_detection_pv_heatmap",
              "fig06_detection_pv_heatmap")
    copy_pair(PAPER / "real_sar_figures/output/fig12_clean_sar_detection",
              "fig13_clean_sar_detection")
    copy_pair(PAPER / "real_sar_figures/output/fig13_injected_sar_detection",
              "fig14_injected_sar_detection")
    copy_pair(PAPER / "real_sar_figures/output/fig14_injection_role_process",
              "fig15_injection_role_process")
    copy_pair(PAPER / "real_sar_figures/output/fig15_query_artefact_heatmap",
              "fig16_query_artefact_heatmap")
    copy_pair(PAPER / "real_sar_figures/output/fig16_same_case_ablation",
              "fig17_same_case_ablation")
    build_qualitative_composite()


def write_manifest() -> None:
    sources = sorted({
        EVAL / "base_main/coco_results_test_nosuppress.json",
        EVAL / "acm_main/coco_results_test_nosuppress.json",
        EVAL / "acm_main/coco_results_test.json",
        LOCAL_EVAL / "base_s23_main/coco_results_test_nosuppress.json",
        LOCAL_EVAL / "acm_s23_main/coco_results_test.json",
        LOCAL_EVAL / "base_s7_main/coco_results_test_nosuppress.json",
        LOCAL_EVAL / "acm_s7_main/coco_results_test.json",
        LOCAL_EVAL / "abl_injonly_main/coco_results_test_nosuppress.json",
        LOCAL_EVAL / "abl_nopv_main/coco_results_test_nosuppress.json",
        LOCAL_EVAL / "abl_lam05_main/coco_results_test_nosuppress.json",
        LOCAL_EVAL / "abl_lam05_main/coco_results_test.json",
        LOCAL_EVAL / "abl_lam20_main/coco_results_test_nosuppress.json",
        LOCAL_EVAL / "abl_lam20_main/coco_results_test.json",
        OFFSET_JSON,
        HERE / "fig4_fppi_recall_points.csv",
        *[FPPI / f / "summary.json" for f in (
            "full_base_clean", "full_base_inj", "full_acm_clean", "full_acm_inj",
            "full_acm_clean_nosup", "full_acm_inj_nosup", "hrs_base_clean", "hrs_base_inj",
            "hrs_acm_clean", "hrs_acm_inj", "hrs_acm_clean_nosup", "hrs_acm_inj_nosup")],
        *[LOCAL_FPPI / f / "summary.json" for f in (
            "abl_injonly_inj_nosup", "abl_injonly_clean_nosup", "abl_nopv_inj_nosup",
            "abl_nopv_clean_nosup", "abl_lam05_inj_nosup", "abl_lam05_inj_sup",
            "abl_lam05_clean_nosup", "abl_lam05_clean_sup", "abl_lam20_inj_nosup",
            "abl_lam20_inj_sup", "abl_lam20_clean_nosup", "abl_lam20_clean_sup")],
        *[EVAL / f"attr_{t}.json" for t in ("ssdd_base", "ssdd_acm", "hrs_base", "hrs_acm")],
        *[LOCAL_EVAL / f for f in (
            "attr_abl_injonly_nosup.json", "attr_abl_nopv_nosup.json",
            "attr_acm_nosup.json")],
        GT_TEST,
    })
    manifest = {
        "python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "font": "Times New Roman",
        "project_root": str(ROOT),
        "note": "All statistical values come from saved experiment JSON/CSV; real-SAR figures are copied "
                "byte-for-byte from their own generators. No external SOTA numbers are fabricated.",
        "sources": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(p)}
                    for p in sources if p.exists()],
        "outputs": [{"path": p.name, "sha256": sha256(p)}
                    for p in sorted(FINAL.glob("fig*")) if p.is_file()],
        "data": [{"path": p.name, "sha256": sha256(p)}
                 for p in sorted(DATA.glob("*"))
                 if p.is_file() and p.name != "manifest.json"],
    }
    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    setup_style()
    FINAL.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    figure_overview()
    figure_acm_mechanism()
    figure_offsets()
    figure_protocol_baseline()
    figure_cross_domain()
    figure_fppi_recall()
    figure_gain_decomposition()
    figure_role_ablation()
    figure_firing_types()
    copy_existing_assets()
    write_manifest()
    print(f"[done] final figures -> {FINAL}")
    print(f"[done] plotted data  -> {DATA}")


if __name__ == "__main__":
    main()
