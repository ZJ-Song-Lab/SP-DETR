#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ablation figures for the ACM paper (local, zero-GPU-cost):

  Fig. 6 - Ghost firing rate by artefact type (1st-order ghost / 2nd-order
           ghost / sidelobe), Base vs +ACM, on SSDD-injected and
           HRSID-injected (zero-shot). Source: eval_acm/attr_*.json
           (ghost_firing_rate.{ghost_o1,ghost_o2,sidelobe}).

  Fig. 7 - Gain decomposition waterfall: Base -> +ACM (training side,
           PV head not applied at inference) -> +PV suppression
           (s' = s * (1 - p_art)). Three panels: SSDD test mAP50:95,
           FPPI @ SSDD-injected, FPPI @ HRSID-injected (zero-shot).
           Source: coco_results_test{,_nosuppress}.json + fppi summaries
           (numbers as reported in Tables 1-2 of the manuscript).

Outputs (300 dpi):
  kimipaper/figures/fig6_firing_by_type.png
  kimipaper/figures/fig7_gain_decomposition.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ATTR_DIR = r"D:\3-dinghuibianyuan\code\remote_artifacts\eval_acm"
OUT_DIR = r"D:\3-dinghuibianyuan\kimipaper\figures"
os.makedirs(OUT_DIR, exist_ok=True)

C_BASE, C_ACM = "#1f77b4", "#d62728"
C_UP, C_DOWN, C_FLAT = "#2ca02c", "#7f7f7f", "#7f7f7f"


def firing(tag):
    d = json.load(open(os.path.join(ATTR_DIR, f"attr_{tag}.json"), encoding="utf-8"))
    g = d["ghost_firing_rate"]
    return {k: (g[k]["rate"], g[k]["fired"], g[k]["total"])
            for k in ("ghost_o1", "ghost_o2", "sidelobe")}


def fig6():
    panels = [
        ("SSDD-injected", firing("ssdd_base"), firing("ssdd_acm")),
        ("HRSID-injected (zero-shot)", firing("hrs_base"), firing("hrs_acm")),
    ]
    types = [("ghost_o1", "1st-order ghost"), ("ghost_o2", "2nd-order ghost"),
             ("sidelobe", "Sidelobe")]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for ax, (name, b, a) in zip(axes, panels):
        xs = range(len(types))
        w = 0.36
        bv = [b[k][0] * 100 for k, _ in types]
        av = [a[k][0] * 100 for k, _ in types]
        ax.bar([x - w / 2 for x in xs], bv, w, color=C_BASE, label="Host reference")
        ax.bar([x + w / 2 for x in xs], av, w, color=C_ACM, label="SP-DETR-N")
        for i, (k, _) in enumerate(types):
            ax.annotate(f"{b[k][1]}/{b[k][2]}", (i - w / 2, bv[i]),
                        ha="center", va="bottom", fontsize=8, color=C_BASE)
            ax.annotate(f"{a[k][1]}/{a[k][2]}", (i + w / 2, av[i]),
                        ha="center", va="bottom", fontsize=8, color=C_ACM)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([t for _, t in types], fontsize=9)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, 50)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
    axes[0].set_ylabel("Ghost firing rate (%)", fontsize=10)
    axes[0].legend(fontsize=9, loc="upper right")
    fig.suptitle("Firing rate by artefact type (conf = 0.3, fired/total annotated)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(OUT_DIR, "fig6_firing_by_type.png")
    fig.savefig(p, dpi=300)
    print("saved", p)


def fig7():
    # (values as in Tables 1-2; acm-nosup = training-side ACM without PV mult.)
    panels = [
        ("SSDD test mAP$_{50:95}$", [0.621, 0.640, 0.637], "{:.3f}", False),
        ("FPPI @ SSDD-injected", [2.022, 0.413, 0.413], "{:.3f}", True),
        ("FPPI @ HRSID-injected (zero-shot)", [1.145, 0.185, 0.185], "{:.3f}", True),
    ]
    labels = ["Host\nreference", "SP-DETR-N\n(no PV)", "SP-DETR-N\n(with PV)"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, (name, v, fmt, lower_better) in zip(axes, panels):
        v0, v1, v2 = v
        # waterfall bars
        ax.bar(0, v0, 0.55, color=C_BASE)
        ax.bar(1, v1 - v0, 0.55, bottom=v0, color=C_DOWN if v1 < v0 else C_UP)
        ax.bar(2, v2 - v1, 0.55, bottom=v1, color=C_DOWN if v2 < v1 else C_FLAT,
               hatch="//" if v2 == v1 else "")
        # level guides
        for x, lev in [(1.28, v1), (2.28, v2)]:
            ax.hlines(lev, x - 0.55, x, color="#999999", linewidth=0.8,
                      linestyle=":")
        # value / delta annotations
        ax.annotate(fmt.format(v0), (0, v0), ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=C_BASE)
        d1, d2 = v1 - v0, v2 - v1
        ax.annotate(("+" if d1 > 0 else "") + f"{d1:.3f}", (1, max(v0, v1)),
                    ha="center", va="bottom", fontsize=9, color=C_DOWN if d1 < 0 else C_UP)
        top = max(v0, v1, v2)
        ax.annotate(("+" if d2 > 0 else "") + f"{d2:.3f}" if d2 != 0 else "0.000",
                    (2, max(v1, v2)), ha="center", va="bottom", fontsize=9,
                    color=C_DOWN if d2 < 0 else C_FLAT)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, top * 1.22)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
    axes[0].set_ylabel("value", fontsize=10)
    fig.suptitle("SP-DETR-N gain decomposition: role learning vs physical-validity suppression", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(OUT_DIR, "fig7_gain_decomposition.png")
    fig.savefig(p, dpi=300)
    print("saved", p)


if __name__ == "__main__":
    fig6()
    fig7()
