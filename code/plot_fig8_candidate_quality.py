# -*- coding: utf-8 -*-
"""Five-panel candidate-quality schematic on one fixed SSDD SAR scene.

The image, GT boxes, candidate geometry and centre coordinates are shared by
all panels. Only candidate/centre colours change between quality levels. The
four levels are conceptual labels, not measured IoU values.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = r"D:\3-dinghuibianyuan"
DATA_DIR = os.path.join(ROOT, "code", "dataset_ssdd", "test")
OUT_DIR = os.path.join(ROOT, "kimipaper", "figures")
IMAGE_NAME = "001151.jpg"
OUT_STEM = "fig8_candidate_quality_levels"

C_GT = "#00FF00"
LEVELS = [
    ("(a) Input + GT", "#BDBDBD"),
    ("(b) Poor", "#D62728"),
    ("(c) Average", "#FF9F1C"),
    ("(d) Good", "#1F77B4"),
    ("(e) Optimal", "#009E73"),
]


def load_scene():
    with open(os.path.join(DATA_DIR, "_annotations.coco.json"), encoding="utf-8") as f:
        coco = json.load(f)
    image = next(im for im in coco["images"] if im["file_name"] == IMAGE_NAME)
    gt = [ann["bbox"] for ann in coco["annotations"] if ann["image_id"] == image["id"]]
    arr = np.asarray(Image.open(os.path.join(DATA_DIR, IMAGE_NAME)).convert("RGB"))
    return arr, gt


def expand_box(box, scale=1.30):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    return [cx - scale * w / 2, cy - scale * h / 2, scale * w, scale * h]


def main():
    arr, gt = load_scene()
    h, w = arr.shape[:2]

    # Fixed candidate geometry: five ship-centred proposals and three background
    # proposals. These exact boxes and centres are reused in every panel.
    candidates = [expand_box(box) for box in gt]
    candidates.extend([
        [0.06 * w, 0.42 * h, 0.075 * w, 0.065 * h],
        [0.72 * w, 0.40 * h, 0.075 * w, 0.065 * h],
        [0.53 * w, 0.72 * h, 0.075 * w, 0.065 * h],
    ])

    panel_w = 2.85
    fig, axes = plt.subplots(
        1, 5, figsize=(5 * panel_w, panel_w * h / w + 1.12), sharex=True, sharey=True
    )
    for ax, (title, colour) in zip(axes, LEVELS):
        ax.imshow(arr)
        for box in gt:
            x, y, bw, bh = box
            ax.add_patch(Rectangle(
                (x, y), bw, bh, fill=False, edgecolor=C_GT, linewidth=0.9,
                linestyle=(0, (3, 2)), zorder=3
            ))
        for box in candidates:
            x, y, bw, bh = box
            rect = Rectangle(
                (x, y), bw, bh, fill=False, edgecolor=colour, linewidth=1.25, zorder=4
            )
            rect.set_path_effects([pe.withStroke(linewidth=1.8, foreground="black", alpha=0.55)])
            ax.add_patch(rect)
            cx, cy = x + bw / 2, y + bh / 2
            ax.scatter(
                [cx], [cy], s=17, marker="o", facecolor=colour, edgecolor="black",
                linewidth=0.45, zorder=5
            )
        ax.set_title(title, fontsize=11, pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#D0D0D0")
            spine.set_linewidth(0.7)

    fig.suptitle("Candidate-quality levels on a fixed SAR scene", fontsize=13, y=0.985)
    fig.text(
        0.5, 0.025,
        "Identical image, GT, candidate boxes and centre locations in all panels; "
        "only candidate colours change. Quality levels are schematic (not measured IoU).",
        ha="center", va="bottom", fontsize=9, color="#404040"
    )
    fig.text(
        0.5, 0.085,
        "Dashed green: ground truth (GT)     Solid boxes + centre dots: fixed candidates",
        ha="center", va="bottom", fontsize=9, color="#303030"
    )
    fig.subplots_adjust(left=0.012, right=0.988, top=0.82, bottom=0.19, wspace=0.035)

    os.makedirs(OUT_DIR, exist_ok=True)
    png_path = os.path.join(OUT_DIR, OUT_STEM + ".png")
    pdf_path = os.path.join(OUT_DIR, OUT_STEM + ".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"scene={IMAGE_NAME}; GT={len(gt)}; candidates={len(candidates)}")
    print("saved", png_path)
    print("saved", pdf_path)


if __name__ == "__main__":
    main()
