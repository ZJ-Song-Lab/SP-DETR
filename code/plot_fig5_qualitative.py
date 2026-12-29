# -*- coding: utf-8 -*-
"""
Fig. 5 (qualitative): base detector vs. +ACM (ours) on ghost-injected SAR images.

Each selected image produces one figure with a single row of three panels:
  (a) injected input + GT ships (green) + injected artefacts (yellow dashed)
  (b) Base detections, conf >= 0.3 (white = TP vs GT, red = FP)
  (c) +ACM detections, conf >= 0.3 (white = TP vs GT, red = FP)

Case selection criteria (verified at run time, see verify_case):
  * base fires on >= 1 injected artefact (IoU >= 0.1, conf >= 0.3);
  * ACM fires on none of the injected artefacts;
  * ACM still detects the real ships (>= 1 TP at IoU >= 0.5 vs GT).

Selected images (kept here on purpose; the figures themselves stay filename-free):
  SSDD  001151.jpg : base 5 TP / 9 FP (3 on ghosts) vs ACM 5 TP / 0 FP
  SSDD  001031.jpg : base 3 TP / 4 FP (2 on ghosts) vs ACM 3 TP / 0 FP
  SSDD  000011.jpg : base 1 TP / 1 FP (ghost)        vs ACM 1 TP / 0 FP
  HRSID P0065_1200_2000_5400_6200.jpg : base 5 TP / 5 FP (4 on ghosts) vs ACM 5 TP / 0 FP
  HRSID P0081_1800_2600_3600_4400.jpg : base 4 TP / 8 FP (4 on ghosts) vs ACM 4 TP / 0 FP

Outputs (300 dpi):
  kimipaper/figures/fig5_qualitative_case{1..5}.png
  kimipaper/figures/fig5_qualitative.png  (copy of the best single case)
"""

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 10.5,
    "axes.unicode_minus": False,
})
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = r"D:\3-dinghuibianyuan"
GHOST = os.path.join(ROOT, "code", "runs", "ghost_evalset")
EVAL = os.path.join(ROOT, "code", "remote_artifacts", "eval_acm")
OUT_DIR = os.path.join(ROOT, "kimipaper", "figures")

CONF = 0.3     # score threshold for drawn detections
IOU_TP = 0.5   # detection <-> GT IoU for TP
IOU_ART = 0.1  # detection <-> artefact IoU for "fired on artefact"

PANEL_H = 2.9   # panel height, inches
TITLE_FS = 10.5
C_GT, C_ART, C_TP, C_FP = "#00FF00", "#FFCC00", "white", "#FF0000"

DATASETS = {
    "ssdd": dict(
        inj_dir=os.path.join(GHOST, "ssdd_inj"),
        base_json=os.path.join(EVAL, "base_ssdd_inj", "coco_results_test_nosuppress.json"),
        acm_json=os.path.join(EVAL, "acm_ssdd_inj", "coco_results_test.json"),
        score_fs=6.0,
    ),
    "hrs200": dict(
        inj_dir=os.path.join(GHOST, "hrs200_inj"),
        base_json=os.path.join(EVAL, "base_hrs_inj", "coco_results_test_nosuppress.json"),
        acm_json=os.path.join(EVAL, "acm_hrs_inj", "coco_results_test.json"),
        score_fs=5.0,
    ),
}

CASES = [
    ("ssdd", "001151.jpg"),
    ("ssdd", "001031.jpg"),
    ("ssdd", "000011.jpg"),
    ("hrs200", "P0065_1200_2000_5400_6200.jpg"),
    ("hrs200", "P0081_1800_2600_3600_4400.jpg"),
]
BEST_CASE = 3  # 0-based index into CASES; also saved as fig5_qualitative.png


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def xywh2xyxy(b):
    return [float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3])]


def iou(a, b):
    ix, iy = max(a[0], b[0]), max(a[1], b[1])
    iw, ih = max(0.0, min(a[2], b[2]) - ix), max(0.0, min(a[3], b[3]) - iy)
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Dataset:
    def __init__(self, name):
        cfg = DATASETS[name]
        self.name = name
        self.cfg = cfg
        coco = load_json(os.path.join(cfg["inj_dir"], "_annotations.coco.json"))
        self.name2id = {im["file_name"]: im["id"] for im in coco["images"]}
        self.gt = {}
        for ann in coco["annotations"]:
            self.gt.setdefault(ann["image_id"], []).append(xywh2xyxy(ann["bbox"]))
        self.artefacts = load_json(os.path.join(cfg["inj_dir"], "artefacts.json"))["images"]
        self.dets = {}
        for tag in ("base", "acm"):
            per_img = {}
            for d in load_json(cfg[f"{tag}_json"]):
                if d["score"] >= CONF:
                    per_img.setdefault(d["image_id"], []).append((xywh2xyxy(d["bbox"]), d["score"]))
            self.dets[tag] = per_img


def analyse(ds, fname):
    iid = ds.name2id[fname]
    gts = ds.gt.get(iid, [])
    rec = ds.artefacts[fname]
    arts, kinds = rec["boxes"], rec["kinds"]
    res = {"fname": fname, "iid": iid, "gts": gts, "arts": arts, "kinds": kinds}
    for tag in ("base", "acm"):
        tp, art_fp, oth_fp = [], [], []
        for box, s in ds.dets[tag].get(iid, []):
            if any(iou(box, g) >= IOU_TP for g in gts):
                tp.append((box, s))
            elif any(iou(box, a) >= IOU_ART for a in arts):
                art_fp.append((box, s))
            else:
                oth_fp.append((box, s))
        res[tag] = dict(tp=tp, art_fp=art_fp, oth_fp=oth_fp)
    return res


def verify_case(case):
    b, a = case["base"], case["acm"]
    assert len(b["art_fp"]) >= 1, f"{case['fname']}: base fires on no artefact"
    assert len(a["art_fp"]) == 0, f"{case['fname']}: ACM still fires on an artefact"
    assert len(a["tp"]) >= 1, f"{case['fname']}: ACM detects no real ship"


def draw_box(ax, box, color, lw, ls="solid", label=None, fs=5.0, stroke=False, zorder=5):
    x1, y1, x2, y2 = box
    rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                     edgecolor=color, lw=lw, linestyle=ls, zorder=zorder)
    if stroke:  # dark outline so white boxes stay visible on bright pixels
        rect.set_path_effects([pe.withStroke(linewidth=lw + 1.1, foreground="black")])
    ax.add_patch(rect)
    if label is None:
        return
    txt = dict(color=color, fontsize=fs, ha="left", zorder=zorder + 1, clip_on=False,
               path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
    if y1 >= 16:  # above the box unless it touches the top edge
        ax.text(x1, y1 - 1.5, label, va="bottom", **txt)
    else:
        ax.text(x1, y2 + 1.5, label, va="top", **txt)


def render_case(ds, case, out_path):
    img = Image.open(os.path.join(ds.cfg["inj_dir"], case["fname"]))
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    ar = w / h
    fs = ds.cfg["score_fs"]

    fig, axes = plt.subplots(1, 3, figsize=(3 * ar * PANEL_H + 0.8, PANEL_H + 0.55),
                             layout="constrained")
    for ax in axes:
        ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None)
        ax.set_xticks([]), ax.set_yticks([])

    # (a) input + GT (green) + artefacts (yellow dashed)
    for g in case["gts"]:
        draw_box(axes[0], g, C_GT, 1.2)
    for a in case["arts"]:
        draw_box(axes[0], a, C_ART, 1.2, ls=(0, (4, 2)))
    axes[0].set_title("(a) Input + GT + artefacts", fontsize=TITLE_FS)

    # (b) base / (c) +ACM detections: white = TP, red = FP, score printed on each box
    for ax, tag, title in ((axes[1], "base", "(b) Host reference (FP in red)"),
                           (axes[2], "acm", "(c) SP-DETR-N")):
        for box, s in case[tag]["tp"]:
            draw_box(ax, box, C_TP, 1.0, label=f"{s:.2f}", fs=fs, stroke=True)
        for box, s in case[tag]["art_fp"] + case[tag]["oth_fp"]:
            draw_box(ax, box, C_FP, 1.2, label=f"{s:.2f}", fs=fs)
        ax.set_title(title, fontsize=TITLE_FS)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = {}
    best_path = None
    for i, (ds_name, fname) in enumerate(CASES, start=1):
        ds = cache.setdefault(ds_name, Dataset(ds_name))
        case = analyse(ds, fname)
        verify_case(case)
        b, a = case["base"], case["acm"]
        b_fp, a_fp = len(b["art_fp"]) + len(b["oth_fp"]), len(a["art_fp"]) + len(a["oth_fp"])
        print(f"[case {i}] {ds_name} {fname} | GT={len(case['gts'])} artefacts={len(case['arts'])}"
              f" | base: TP={len(b['tp'])} FP={b_fp} (on-artefact={len(b['art_fp'])})"
              f" | ACM: TP={len(a['tp'])} FP={a_fp} (on-artefact={len(a['art_fp'])})")
        out_path = os.path.join(OUT_DIR, f"fig5_qualitative_case{i}.png")
        render_case(ds, case, out_path)
        print(f"    saved -> {out_path}")
        if i - 1 == BEST_CASE:
            best_path = out_path
    single = os.path.join(OUT_DIR, "fig5_qualitative.png")
    shutil.copyfile(best_path, single)
    print(f"best single case -> {single}")


if __name__ == "__main__":
    main()
