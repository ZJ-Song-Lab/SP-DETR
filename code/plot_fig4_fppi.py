#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fig. 4 - FPPI vs Recall curves: Host (RF-DETR-Nano) vs SP-DETR-N
on the ghost-injected SSDD and HRSID (zero-shot) evaluation sets.

Metric definitions:
  * per-image greedy matching, detections processed in descending score order;
    a detection matches the unmatched GT with the largest IoU if IoU >= 0.5;
  * recall = #matched GT / #total GT   (GT contains real ships only);
  * FPPI   = #unmatched detections / #images in the eval set
    (no GT on ghost artifacts -> detections on artifacts are FP by construction);
  * score-threshold sweep: 0.05..0.95, step 0.01.

Because greedy matching is run in descending score order, the matches obtained
among detections with score >= t are identical to running greedy on that subset
alone (prefix property), so one pass per result file is enough for all thresholds.

Outputs:
  * D:/3-dinghuibianyuan/kimipaper/figures/fig4_fppi_recall.png  (300 dpi)
  * D:/3-dinghuibianyuan/kimipaper/figures/fig4_fppi_recall_points.csv
"""

import csv
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- paths ----
DET_DIR = r"D:\3-dinghuibianyuan\code\remote_artifacts\eval_acm"
GT_DIR = r"D:\3-dinghuibianyuan\code\runs\ghost_evalset"
OUT_DIR = r"D:\3-dinghuibianyuan\kimipaper\figures"
REF_DIR = r"D:\3-dinghuibianyuan\code\remote_artifacts\fppi_acm"  # official conf=0.3 summaries

IOU_THR = 0.5
CONF_MIN, CONF_MAX, CONF_STEP = 0.05, 0.95, 0.01
CONF_REPORT = 0.30

PANELS = [
    {
        "dataset": "SSDD-injected",
        "gt": os.path.join(GT_DIR, "ssdd_inj", "_annotations.coco.json"),
        "curves": [
            {
                "method": "Host (RF-DETR-Nano)",
                "det": os.path.join(DET_DIR, "base_ssdd_inj", "coco_results_test_nosuppress.json"),
                "color": "#1f77b4",
                "ref_summary": os.path.join(REF_DIR, "full_base_inj", "summary.json"),
            },
            {
                "method": "SP-DETR-N",
                "det": os.path.join(DET_DIR, "acm_ssdd_inj", "coco_results_test.json"),
                "color": "#d62728",
                "ref_summary": os.path.join(REF_DIR, "full_acm_inj", "summary.json"),
            },
        ],
    },
    {
        "dataset": "HRSID-injected (zero-shot)",
        "gt": os.path.join(GT_DIR, "hrs200_inj", "_annotations.coco.json"),
        "curves": [
            {
                "method": "Host (RF-DETR-Nano)",
                "det": os.path.join(DET_DIR, "base_hrs_inj", "coco_results_test_nosuppress.json"),
                "color": "#1f77b4",
                "ref_summary": os.path.join(REF_DIR, "hrs_base_inj", "summary.json"),
            },
            {
                "method": "SP-DETR-N",
                "det": os.path.join(DET_DIR, "acm_hrs_inj", "coco_results_test.json"),
                "color": "#d62728",
                "ref_summary": os.path.join(REF_DIR, "hrs_acm_inj", "summary.json"),
            },
        ],
    },
]

CONFS = np.round(np.arange(CONF_MIN, CONF_MAX + CONF_STEP / 2, CONF_STEP), 4)


# --------------------------------------------------------------- helpers ---
def iou_xywh(a, b):
    """IoU of two boxes in [x, y, w, h] format."""
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def load_gt(path):
    with open(path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    gts_by_img = {}
    for ann in gt["annotations"]:
        gts_by_img.setdefault(ann["image_id"], []).append(ann["bbox"])
    return len(gt["images"]), len(gt["annotations"]), gts_by_img


def load_dets_desc(path):
    with open(path, "r", encoding="utf-8") as f:
        dets = json.load(f)
    by_img = {}
    for d in dets:
        by_img.setdefault(d["image_id"], []).append((d["score"], d["bbox"]))
    for lst in by_img.values():
        lst.sort(key=lambda x: -x[0])
    return by_img


def greedy_match_all(by_img, gts_by_img):
    """One greedy pass per image over ALL detections in descending score order.

    Returns per-image (scores_desc, flags_desc); flag=1 means the detection
    matched an unmatched GT with IoU >= 0.5, flag=0 means it is an FP.
    Prefix property guarantees identical results for any score threshold t.
    """
    per_img = {}
    for img_id, dets in by_img.items():
        gts = gts_by_img.get(img_id, [])
        taken = [False] * len(gts)
        scores, flags = [], []
        for score, bbox in dets:
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gts):
                if taken[j]:
                    continue
                v = iou_xywh(bbox, gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_j >= 0 and best_iou >= IOU_THR:
                taken[best_j] = True
                flags.append(1)
            else:
                flags.append(0)
            scores.append(score)
        per_img[img_id] = (np.asarray(scores, dtype=np.float64),
                           np.asarray(flags, dtype=np.int64))
    return per_img


def sweep_thresholds(per_img, n_images, n_gt, confs):
    """(conf, n_det, n_matched_gt, n_fp, recall, fppi) for each threshold."""
    all_scores = np.concatenate([v[0] for v in per_img.values()])
    all_flags = np.concatenate([v[1] for v in per_img.values()])
    order = np.argsort(-all_scores, kind="stable")
    scores_desc = all_scores[order]
    tp_cum = np.cumsum(all_flags[order])
    fp_cum = np.cumsum(1 - all_flags[order])
    neg_asc = -scores_desc  # ascending

    rows = []
    for c in confs:
        k = int(np.searchsorted(neg_asc, -c, side="right"))  # dets with score >= c
        tp = int(tp_cum[k - 1]) if k > 0 else 0
        fp = int(fp_cum[k - 1]) if k > 0 else 0
        rows.append({"conf": float(c), "n_det": k, "n_matched_gt": tp,
                     "n_fp": fp, "recall": tp / n_gt, "fppi": fp / n_images})
    return rows


# ------------------------------------------------------------------ main ---
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = {}   # (dataset, method) -> rows
    n_stats = {}   # dataset -> (n_images, n_gt)

    for panel in PANELS:
        ds = panel["dataset"]
        n_images, n_gt, gts_by_img = load_gt(panel["gt"])
        n_stats[ds] = (n_images, n_gt)
        print(f"[{ds}] images={n_images}, GT boxes={n_gt}")
        for curve in panel["curves"]:
            by_img = load_dets_desc(curve["det"])
            per_img = greedy_match_all(by_img, gts_by_img)
            rows = sweep_thresholds(per_img, n_images, n_gt, CONFS)
            results[(ds, curve["method"])] = rows
            # transparency: recall>0 with FPPI==0 cannot appear on a log axis
            hidden = [r for r in rows if r["fppi"] == 0.0 and r["recall"] > 0]
            if hidden:
                hs = max(r["recall"] for r in hidden)
                print(f"  note: {curve['method']}: {len(hidden)} sweep point(s) with "
                      f"FPPI=0 but recall up to {hs:.4f} (not drawn on log axis)")

    # ------------------------------------------------ CSV of curve points --
    csv_path = os.path.join(OUT_DIR, "fig4_fppi_recall_points.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "conf", "n_det", "n_matched_gt",
                    "recall", "n_fp", "fppi"])
        for (ds, method), rows in results.items():
            for r in rows:
                w.writerow([ds, method, f"{r['conf']:.2f}", r["n_det"],
                            r["n_matched_gt"], f"{r['recall']:.6f}",
                            r["n_fp"], f"{r['fppi']:.6f}"])
    print(f"\nCSV saved: {csv_path}")

    # ------------------------------------------------- conf=0.3 reporting --
    print(f"\n===== Operating point at conf={CONF_REPORT:.2f} (for the paper table) =====")
    for panel in PANELS:
        ds = panel["dataset"]
        n_images, n_gt = n_stats[ds]
        print(f"\n[{ds}]  (n_images={n_images}, n_gt={n_gt})")
        for curve in panel["curves"]:
            r = min(results[(ds, curve["method"])],
                    key=lambda x: abs(x["conf"] - CONF_REPORT))
            line = (f"  {curve['method']:<20s} conf=0.30: FPPI={r['fppi']:.4f} "
                    f"(FP={r['n_fp']}/{n_images}), recall={r['recall']:.4f} "
                    f"(matched GT={r['n_matched_gt']}/{n_gt}), n_det={r['n_det']}")
            print(line)
            if os.path.exists(curve["ref_summary"]):
                with open(curve["ref_summary"], "r", encoding="utf-8") as f:
                    ref = json.load(f)
                off_fppi = ref["subsets"]["all"]["FPPI"]
                print(f"    official single point ({os.path.basename(os.path.dirname(curve['ref_summary']))}): "
                      f"FPPI={off_fppi:.4f}, gt_recall_proxy={ref['gt_recall_proxy']:.4f} "
                      f"(official FP counts rule-based subsets only)")

    # ------------------------------------------------------------- figure --
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 12.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "legend.fontsize": 10.5,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3))

    # common x-range across panels for comparability
    all_pos_fppi = np.concatenate([
        np.array([r["fppi"] for r in rows])
        for rows in results.values()
    ])
    all_pos_fppi = all_pos_fppi[all_pos_fppi > 0]
    x_min = max(all_pos_fppi.min() * 0.45, 1e-3)
    x_max = all_pos_fppi.max() * 2.2

    for ax, panel in zip(axes, PANELS):
        for curve in panel["curves"]:
            rows = results[(panel["dataset"], curve["method"])]
            fppi = np.array([r["fppi"] for r in rows])
            recall = np.array([r["recall"] for r in rows])
            mask = fppi > 0  # log axis cannot show FPPI=0
            ax.plot(fppi[mask], recall[mask], color=curve["color"],
                    lw=2.0, label=curve["method"], solid_capstyle="round")
        ax.set_xscale("log")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-0.02, 1.03)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("FPPI (false positives per image)")
        ax.set_ylabel("Recall")
        ax.set_title(panel["dataset"])
        ax.grid(True, which="major", ls=":", lw=0.6, alpha=0.45)
        ax.grid(True, which="minor", ls=":", lw=0.4, alpha=0.22)
        ax.legend(loc="lower right", frameon=False)

    fig.tight_layout()
    png_path = os.path.join(OUT_DIR, "fig4_fppi_recall.png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure saved: {png_path}")


if __name__ == "__main__":
    main()
