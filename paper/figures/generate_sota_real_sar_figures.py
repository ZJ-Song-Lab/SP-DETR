# -*- coding: utf-8 -*-
r"""Generate real-SAR SOTA comparison figures (Fig. 18-22).

All pixels, ground-truth boxes, control artefacts, detection boxes and scores
come from saved evaluation JSON files.  No detection, image or dense feature
map is synthesized.  The heat maps in Fig. 20 are explicitly derived spatial
fields of saved detections (Gaussian splats of boxes with score >= 0.3); they
are not network attention maps.  Fig. 22 is an empirical histogram of false-
positive box centres in normalized image coordinates.

Run:
    D:\3-dinghuibianyuan\code\.venv\Scripts\python.exe `
        D:\3-dinghuibianyuan\kimipaper\figures\generate_sota_real_sar_figures.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CODE = PROJECT / "code"
OUT = HERE / "final"
DATA = HERE / "final_data"
SETS = CODE / "runs" / "ghost_evalset"
EVAL = CODE / "remote_artifacts" / "eval_acm"
LAND = json.loads((CODE / "runs" / "fppi" / "land_cache_v2.json").read_text(encoding="utf-8"))

CONF = 0.3
IOU_TP = 0.5
IOU_ART = 0.3
NEAR_LO, NEAR_HI = 0.01, 0.60
BINS_FP = 30

ALLM = ["Host", "SP-DETR-N", "YOLO11n", "YOLOv8s", "YOLO11s", "YOLO26s",
        "YOLOv12s", "YOLOv13s", "RT-DETR-l", "D-FINE-S", "RT-DETR-l (512)"]
VIS4 = ["RT-DETR-l", "D-FINE-S", "Host", "SP-DETR-N"]
RUN_MAP = {"YOLO11n": "yolo11n_s13", "YOLOv8s": "yolov8s_s13",
           "YOLO11s": "yolo11s_s13", "YOLO26s": "yolo26s_s13",
           "YOLOv12s": "yolo12s_s13", "YOLOv13s": "yolov13s_s13",
           "RT-DETR-l": "rtdetr_l_s13", "D-FINE-S": "dfine_s_s13",
           "RT-DETR-l (512)": "rtdetr_l_s13_512"}
PARAMS = {"Host": 30.3, "SP-DETR-N": 30.3, "YOLO11n": 2.605, "YOLOv8s": 11.136,
          "YOLO11s": 9.428, "YOLO26s": 9.949, "YOLOv12s": 9.254, "YOLOv13s": 9.553,
          "RT-DETR-l": 32.808, "D-FINE-S": 10.22, "RT-DETR-l (512)": 32.808}
FAMILY = {"Host": "DETR reference", "SP-DETR-N": "DETR + ACM/PV", "YOLO11n": "YOLO",
          "YOLOv8s": "YOLO", "YOLO11s": "YOLO", "YOLO26s": "YOLO", "YOLOv12s": "YOLO",
          "YOLOv13s": "YOLO", "RT-DETR-l": "DETR", "D-FINE-S": "DETR",
          "RT-DETR-l (512)": "DETR"}
MAP_FULL = {"Host": 0.6208, "SP-DETR-N": 0.6368, "YOLO11n": 0.6084, "YOLOv8s": 0.6038,
            "YOLO11s": 0.6064, "YOLO26s": 0.6194, "YOLOv12s": 0.5905, "YOLOv13s": 0.5657,
            "RT-DETR-l": 0.6501, "D-FINE-S": 0.6785, "RT-DETR-l (512)": 0.6220}

C_GT = "#00E5A0"
C_TP = "#35E7FF"
C_FP = "#FF4D4D"
C_GHOST = "#FFB000"
C_ART = "#FFD166"

CASES = [
    dict(dataset="SSDD", region="near", filename="001039.jpg", short="001039"),
    dict(dataset="SSDD", region="off", filename="000299.jpg", short="000299"),
    dict(dataset="HRSID", region="near", filename="P0008_1200_2000_8400_9200.jpg", short="P0008"),
    dict(dataset="HRSID", region="off", filename="P0005_4760_5560_6600_7400.jpg", short="P0005"),
]
HEAT_ROWS = [
    dict(dataset="SSDD", region="near", condition="clean", filename="001039.jpg", short="001039"),
    dict(dataset="SSDD", region="off", condition="inj", filename="000299.jpg", short="000299"),
    dict(dataset="HRSID", region="near", condition="inj", filename="P0008_1200_2000_8400_9200.jpg", short="P0008"),
    dict(dataset="HRSID", region="off", condition="inj", filename="P0005_4760_5560_6600_7400.jpg", short="P0005"),
]
REGION_LABEL = {"near": "near-shore", "off": "offshore", "land_heavy": "land-heavy"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def setup_style():
    if "Times New Roman" not in {f.name for f in fm.fontManager.ttflist}:
        raise RuntimeError("Times New Roman is required but was not found")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.titlesize": 10.5, "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })


def det_path(method: str, dataset: str, condition: str) -> Path:
    if method == "Host":
        d = f"base_{'ssdd' if dataset == 'SSDD' else 'hrs'}_{condition}"
        return EVAL / d / "coco_results_test_nosuppress.json"
    if method == "SP-DETR-N":
        d = f"acm_{'ssdd' if dataset == 'SSDD' else 'hrs'}_{condition}"
        return EVAL / d / "coco_results_test.json"
    suff = {"SSDD": {"clean": "test", "inj": "ssdd_injected"},
            "HRSID": {"clean": "hrsid200_clean", "inj": "hrsid200_injected"}}[dataset][condition]
    if method == "RT-DETR-l":
        return CODE / "runs" / "sota" / "rtdetr_l_s13" / "eval_full" / f"coco_results_{suff}.json"
    run = RUN_MAP[method]
    return CODE / "runs" / "sota" / run / "eval" / f"coco_results_{suff}.json"


def xyxy_from_xywh(b):
    x, y, w, h = [float(v) for v in b[:4]]
    return np.array([x, y, x + w, y + h], dtype=float)


def iou_one(a: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.zeros(0)
    ix1 = np.maximum(a[0], boxes[:, 0]); iy1 = np.maximum(a[1], boxes[:, 1])
    ix2 = np.minimum(a[2], boxes[:, 2]); iy2 = np.minimum(a[3], boxes[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
    ba = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return inter / np.clip(aa + ba - inter, 1e-9, None)


def load_dataset(dataset: str):
    tag = "ssdd" if dataset == "SSDD" else "hrs200"
    out = {}
    for cond, dirn in [("clean", f"{tag}_clean"), ("inj", f"{tag}_inj")]:
        sd = SETS / dirn
        coco = read_json(sd / "_annotations.coco.json")
        id2f = {im["id"]: im["file_name"] for im in coco["images"]}
        files = {im["file_name"]: im for im in coco["images"]}
        gt = {fn: [] for fn in files}
        for ann in coco["annotations"]:
            gt[id2f[ann["image_id"]]].append(xyxy_from_xywh(ann["bbox"]))
        gt = {fn: np.asarray(v, float).reshape(-1, 4) for fn, v in gt.items()}
        arts = {}
        if cond == "inj":
            raw = read_json(sd / "artefacts.json")["images"]
            arts = {fn: [np.asarray(b, float) for b in rec.get("boxes", [])]
                    for fn, rec in raw.items()}
        dets = {}
        for m in ALLM:
            p = det_path(m, dataset, cond)
            if not p.exists():
                raise FileNotFoundError(p)
            by = {}
            for rec in read_json(p):
                if rec["score"] < CONF:
                    continue
                by.setdefault(rec["image_id"], []).append(
                    dict(xyxy=xyxy_from_xywh(rec["bbox"]), score=float(rec["score"])))
            dets[m] = by
        out[cond] = dict(dir=sd, files=files, id2f=id2f, gt=gt, arts=arts, dets=dets)
    return out


def region_of(im_info: dict):
    key = f"{im_info['width']}x{im_info['height']}|{im_info['file_name']}"
    lf = LAND.get(key)
    if lf is None:
        return "unknown", None
    if lf < NEAR_LO:
        return "off", lf
    if lf <= NEAR_HI:
        return "near", lf
    return "land_heavy", lf


def score_detections(det_list, gt, arts):
    kept = []
    matched_gt = set()
    for d in det_list:
        box = d["xyxy"]
        ious = iou_one(box, gt)
        if len(ious) and ious.max() >= IOU_TP:
            status = "tp"
            matched_gt.add(int(ious.argmax()))
        else:
            a_ious = [iou_one(box, np.asarray([a]))[0] for a in arts] if arts else []
            status = "ghost" if (a_ious and max(a_ious) >= IOU_ART) else "fp"
        kept.append(dict(box=box, score=d["score"], status=status))
    fired_arts = set()
    for ai, a in enumerate(arts):
        for d in kept:
            if d["status"] == "ghost" and iou_one(d["box"], np.asarray([a]))[0] >= IOU_ART:
                fired_arts.add(ai)
                break
    fp = sum(1 for d in kept if d["status"] != "tp")
    return dict(dets=kept, n_det=len(kept), tp=len(matched_gt), fp=fp,
                fn=max(len(gt) - len(matched_gt), 0), ghost_fp=sum(1 for d in kept if d["status"] == "ghost"),
                fired=len(fired_arts), arts=len(arts))


def compute_all():
    datasets = {ds: load_dataset(ds) for ds in ("SSDD", "HRSID")}
    stats = {}
    for ds, data in datasets.items():
        for cond in ("clean", "inj"):
            d = data[cond]
            for fn, info in d["files"].items():
                reg, lf = region_of(info)
                for m in ALLM:
                    s = score_detections(d["dets"][m].get(info["id"], []), d["gt"][fn], d["arts"].get(fn, []))
                    stats[(ds, cond, fn, m)] = dict(s, region=reg, land_frac=lf,
                                                    n_gt=len(d["gt"][fn]), n_art=len(d["arts"].get(fn, [])))
    return datasets, stats


def aggregate(stats, datasets, ds, region, cond, method):
    data = datasets[ds][cond]
    rows = [stats[(ds, cond, fn, method)] for fn, im in data["files"].items()
            if region_of(im)[0] == region]
    n = len(rows)
    n_gt = sum(r["n_gt"] for r in rows); n_art = sum(r["n_art"] for r in rows)
    n_det = sum(r["n_det"] for r in rows); tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows); fired = sum(r["fired"] for r in rows)
    return dict(n_images=n, n_gt=n_gt, n_art=n_art, n_det=n_det, tp=tp, fp=fp,
                fppi=fp / max(n, 1), fired=fired,
                firing_pct=100.0 * fired / max(n_art, 1),
                recall_proxy=tp / max(n_gt, 1))


def load_gray(dataset, cond, filename):
    tag = "ssdd" if dataset == "SSDD" else "hrs200"
    p = SETS / f"{tag}_{cond}" / filename
    return np.asarray(Image.open(p).convert("L"), dtype=float)


def draw_boxes(ax, stats_one, ds, cond, filename, datasets, draw_gt=True, draw_art=True, draw_dets=True):
    info = datasets[ds][cond]["files"][filename]
    gt = datasets[ds][cond]["gt"][filename]
    arts = datasets[ds][cond]["arts"].get(filename, [])
    if draw_gt:
        for g in gt:
            ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1],
                                   fill=False, ec=C_GT, lw=0.95, ls="-", zorder=5))
    if draw_art:
        for a in arts:
            ax.add_patch(Rectangle((a[0], a[1]), a[2] - a[0], a[3] - a[1],
                                   fill=False, ec=C_ART, lw=1.05, ls=(0, (4, 2)), zorder=6))
    if draw_dets and stats_one is not None:
        for d in stats_one["dets"]:
            b = d["box"]; st = d["status"]
            if st == "tp":
                col, lw, ls = C_TP, 0.95, "-"
            elif st == "ghost":
                col, lw, ls = C_GHOST, 1.75, "-"
            else:
                col, lw, ls = C_FP, 1.15, "-"
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                   fill=False, ec=col, lw=lw, ls=ls, zorder=7))
    return info


def panel_img(ax, img):
    lo, hi = np.percentile(img, [1.0, 99.5])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=max(hi, lo + 1e-6), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#444444"); sp.set_linewidth(0.6)


def label_box(ax, text, fontsize=7.7, loc="tl"):
    x, y, ha, va = (0.015, 0.985, "left", "top") if loc == "tl" else (0.985, 0.985, "right", "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fontsize,
            color="white", zorder=10,
            bbox=dict(facecolor="black", alpha=0.64, pad=1.6, edgecolor="none"))


def legend_handles(injected=True):
    hs = [Line2D([0], [0], color=C_GT, lw=1.4, label="GT ship"),
          Line2D([0], [0], color=C_TP, lw=1.4, label="TP detection"),
          Line2D([0], [0], color=C_FP, lw=1.4, label="FP detection")]
    if injected:
        hs += [Line2D([0], [0], color=C_GHOST, lw=2.2, label="Ghost-fired FP"),
               Line2D([0], [0], color=C_ART, lw=1.4, ls=(0, (4, 2)), label="Control artefact")]
    return hs


def render_gallery(datasets, stats, cond):
    nrow, ncol = len(CASES), 5
    fig, axes = plt.subplots(nrow, ncol, figsize=(18.2, 12.8))
    cols = ["Input + GT" + (" + artefacts" if cond == "inj" else ""),
            f"RT-DETR-l\n(SOTA mAP {MAP_FULL['RT-DETR-l']:.3f})",
            f"D-FINE-S\n(latest DETR mAP {MAP_FULL['D-FINE-S']:.3f})",
            f"Host RF-DETR-N\n(mAP {MAP_FULL['Host']:.3f})",
            f"SP-DETR-N (ours)\n(mAP {MAP_FULL['SP-DETR-N']:.3f})"]
    for r, case in enumerate(CASES):
        ds, fn = case["dataset"], case["filename"]
        img = load_gray(ds, cond, fn)
        gt = datasets[ds][cond]["gt"][fn]
        arts = datasets[ds][cond]["arts"].get(fn, [])
        reg, lf = region_of(datasets[ds][cond]["files"][fn])
        n_art = len(arts)
        for c in range(ncol):
            ax = axes[r, c]
            panel_img(ax, img)
            if c == 0:
                draw_boxes(ax, None, ds, cond, fn, datasets)
                label_box(ax, f"{len(gt)} ships" + (f" / {n_art} artefacts" if cond == "inj" else ""))
                title = cols[c]
            else:
                m = VIS4[c - 1]
                s = stats[(ds, cond, fn, m)]
                draw_boxes(ax, s, ds, cond, fn, datasets)
                if cond == "inj":
                    txt = f"TP {s['tp']}  FP {s['fp']}  ghost {s['fired']}/{max(s['arts'], 1)}"
                else:
                    txt = f"TP {s['tp']}  FP {s['fp']}  FN {s['fn']}"
                label_box(ax, txt)
                title = cols[c]
            if r == 0:
                ax.set_title(title, pad=5, linespacing=1.05, fontsize=10.5)
            if c == 0:
                regtxt = "near-shore" if reg == "near" else "offshore"
                ytxt = (f"{ds} · {regtxt}\n{fn}\n"
                        f"land {100*lf:.1f}% · {len(gt)} ships" + (f" · {n_art} art." if cond == "inj" else ""))
                ax.set_ylabel(ytxt, fontsize=7.4, labelpad=6, linespacing=1.25)
    fig.legend(handles=legend_handles(cond == "inj"), loc="lower center", ncol=5 if cond == "inj" else 3,
               frameon=False, bbox_to_anchor=(0.5, 0.012), handlelength=2.2, columnspacing=1.8)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.925, bottom=0.075, wspace=0.025, hspace=0.13)
    name = "fig18_real_sar_sota_clean" if cond == "clean" else "fig19_real_sar_sota_injected"
    return fig, name


def gaussian_field(shape, det_list):
    H, W = shape
    field = np.zeros((H, W), dtype=float)
    for d in det_list:
        x1, y1, x2, y2 = d["box"]
        cx = (x1 + x2) / 2.0; cy = (y1 + y2) / 2.0
        sigma = max(10.0, 0.32 * max(x2 - x1, y2 - y1, 16.0))
        rx = int(np.ceil(3 * sigma)); ry = int(np.ceil(3 * sigma))
        xa = max(0, int(cx) - rx); xb = min(W, int(cx) + rx + 1)
        ya = max(0, int(cy) - ry); yb = min(H, int(cy) + ry + 1)
        if xa >= xb or ya >= yb:
            continue
        yy, xx = np.mgrid[ya:yb, xa:xb]
        blob = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma ** 2)))
        field[ya:yb, xa:xb] += d["score"] * blob
    return field


def render_heatmap_cases(datasets, stats):
    nrow, ncol = len(HEAT_ROWS), 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(16.4, 13.6))
    fields = {}
    vmax = 0.0
    for r, case in enumerate(HEAT_ROWS):
        ds, cond, fn = case["dataset"], case["condition"], case["filename"]
        img = load_gray(ds, cond, fn)
        for c, m in enumerate(VIS4):
            s = stats[(ds, cond, fn, m)]
            fld = gaussian_field(img.shape, s["dets"])
            fields[(r, c)] = fld
            if fld.size:
                vmax = max(vmax, float(fld.max()))
    vmax = max(vmax, 1e-6)
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)
    im = None
    for r, case in enumerate(HEAT_ROWS):
        ds, cond, fn = case["dataset"], case["condition"], case["filename"]
        img = load_gray(ds, cond, fn)
        reg, lf = region_of(datasets[ds][cond]["files"][fn])
        gt = datasets[ds][cond]["gt"][fn]
        arts = datasets[ds][cond]["arts"].get(fn, [])
        for c, m in enumerate(VIS4):
            ax = axes[r, c]
            panel_img(ax, img)
            fld = fields[(r, c)]
            masked = np.ma.masked_less_equal(fld, 1e-9)
            im = ax.imshow(masked, cmap="inferno", norm=norm, alpha=0.72, interpolation="bilinear")
            s = stats[(ds, cond, fn, m)]
            draw_boxes(ax, None, ds, cond, fn, datasets, draw_dets=False)
            if cond == "inj":
                label_box(ax, f"dets {s['n_det']}  FP {s['fp']}  ghost {s['fired']}/{max(s['arts'],1)}")
            else:
                label_box(ax, f"dets {s['n_det']}  FP {s['fp']}  TP {s['tp']}")
            if r == 0:
                ax.set_title(f"{m}\n(detection-score density)", pad=5, linespacing=1.05)
            if c == 0:
                regtxt = "near-shore" if reg == "near" else "offshore"
                ax.set_ylabel(f"{ds} · {regtxt} · {cond}\n{fn}\n"
                              f"land {100*lf:.1f}% · {len(gt)} ships" + (f" · {len(arts)} art." if cond == "inj" else ""),
                              fontsize=7.3, labelpad=6, linespacing=1.25)
    fig.legend(handles=[Line2D([0], [0], color=C_GT, lw=1.4, label="GT ship"),
                        Line2D([0], [0], color=C_ART, lw=1.4, ls=(0, (4, 2)), label="Control artefact")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.006))
    fig.subplots_adjust(left=0.085, right=0.91, top=0.93, bottom=0.05, wspace=0.025, hspace=0.14)
    cax = fig.add_axes([0.928, 0.18, 0.014, 0.66])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8)
    cb.set_label("Detection confidence density\n(Gaussian splat of saved detections, sqrt scale)", fontsize=8.5)
    return fig, "fig20_sota_detection_heatmaps"


def render_regional_matrix(regional_rows):
    # rows keyed by (ds, region, cond, method)
    by = {(r["dataset"], r["region"], r["condition"], r["method"]): r for r in regional_rows}
    fppi_cols = [
        ("SSDD", "near", "clean", "SSDD\nnear\nclean"),
        ("SSDD", "near", "inj", "SSDD\nnear\ninj"),
        ("SSDD", "off", "clean", "SSDD\noff (n=1)\nclean"),
        ("SSDD", "off", "inj", "SSDD\noff (n=1)\ninj"),
        ("HRSID", "near", "clean", "HRSID\nnear\nclean"),
        ("HRSID", "near", "inj", "HRSID\nnear\ninj"),
        ("HRSID", "off", "clean", "HRSID\noff\nclean"),
        ("HRSID", "off", "inj", "HRSID\noff\ninj"),
    ]
    fire_cols = [
        ("SSDD", "near", "inj", "SSDD near\n(n_art=161)"),
        ("SSDD", "off", "inj", "SSDD off\n(n_art=1)"),
        ("HRSID", "near", "inj", "HRSID near\n(n_art=412)"),
        ("HRSID", "off", "inj", "HRSID off\n(n_art=92)"),
    ]
    mat_f = np.array([[by[(ds, REGION_LABEL[reg], cond, m)]["fppi"] for ds, reg, cond, _ in fppi_cols] for m in ALLM], float)
    mat_fire = np.array([[by[(ds, REGION_LABEL[reg], cond, m)]["firing_pct"] for ds, reg, cond, _ in fire_cols] for m in ALLM], float)
    fig = plt.figure(figsize=(17.2, 9.4))
    gs = fig.add_gridspec(1, 5, width_ratios=[8.0, 0.22, 0.5, 4.0, 0.22],
                          wspace=0.08, left=0.085, right=0.985, top=0.86, bottom=0.16)
    ax1 = fig.add_subplot(gs[0, 0]); cax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 3], sharey=ax1); cax2 = fig.add_subplot(gs[0, 4])
    im1 = ax1.imshow(mat_f, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=max(0.01, float(mat_f.max())))
    im2 = ax2.imshow(mat_fire, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=100.0)
    ax1.set_xticks(range(len(fppi_cols))); ax1.set_xticklabels([c[3] for c in fppi_cols], fontsize=8.0)
    ax2.set_xticks(range(len(fire_cols))); ax2.set_xticklabels([c[3] for c in fire_cols], fontsize=8.0)
    ax1.set_yticks(range(len(ALLM))); ax1.set_yticklabels(ALLM, fontsize=9)
    for tick, m in zip(ax1.get_yticklabels(), ALLM):
        if m == "SP-DETR-N":
            tick.set_color("#C62828"); tick.set_fontweight("bold")
    ax2.tick_params(axis="y", left=False, labelleft=False)
    n1 = im1.norm.vmax; n2 = im2.norm.vmax
    for i in range(len(ALLM)):
        for j in range(len(fppi_cols)):
            val = mat_f[i, j]
            col = "white" if val / n1 > 0.62 else "#222222"
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.3, color=col)
            if val <= mat_f[:, j].min() + 1e-9:
                ax1.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#00C853", lw=1.7))
        for j in range(len(fire_cols)):
            val = mat_fire[i, j]
            row = by[(fire_cols[j][0], REGION_LABEL[fire_cols[j][1]], fire_cols[j][2], ALLM[i])]
            col = "white" if val / 100.0 > 0.62 else "#222222"
            ax2.text(j, i, f"{val:.1f}%\n({row['fired']}/{row['n_art']})", ha="center", va="center",
                     fontsize=7.9, color=col, linespacing=1.05)
            if val <= mat_fire[:, j].min() + 1e-9:
                ax2.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#00C853", lw=1.7))
    for ax, ncol in ((ax1, len(fppi_cols)), (ax2, len(fire_cols))):
        ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ALLM), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("(a) FPPI (lower is better)" if ax is ax1 else "(b) Ghost-artefact firing rate (lower is better)",
                     fontsize=11, pad=8)
    cb1 = fig.colorbar(im1, cax=cax1); cb1.ax.tick_params(labelsize=7.5)
    cb1.set_label("FPPI (FP/image)", fontsize=8)
    cb2 = fig.colorbar(im2, cax=cax2); cb2.ax.tick_params(labelsize=7.5)
    cb2.set_label("Firing rate (%)", fontsize=8)
    return fig, "fig21_sota_regional_performance_heatmaps"


def render_spatial_fp(datasets, stats, regional_rows):
    cols = [("near", "clean"), ("near", "inj"), ("off", "clean"), ("off", "inj")]
    col_titles = ["Near-shore · clean", "Near-shore · injected", "Offshore · clean", "Offshore · injected"]
    by = {(r["dataset"], r["region"], r["condition"], r["method"]): r for r in regional_rows}
    grids = {}
    vmax = 0.0
    for mi, m in enumerate(VIS4):
        for ci, (reg, cond) in enumerate(cols):
            hist = np.zeros((BINS_FP, BINS_FP), float)
            data = datasets["HRSID"][cond]
            for fn, info in data["files"].items():
                if region_of(info)[0] != reg:
                    continue
                s = stats[("HRSID", cond, fn, m)]
                for d in s["dets"]:
                    if d["status"] == "tp":
                        continue
                    W, H = info["width"], info["height"]
                    x1, y1, x2, y2 = d["box"]
                    cx = min(max(((x1 + x2) / 2) / W, 1e-5), 1 - 1e-5)
                    cy = min(max(((y1 + y2) / 2) / H, 1e-5), 1 - 1e-5)
                    gx = min(int(cx * BINS_FP), BINS_FP - 1)
                    gy = min(int(cy * BINS_FP), BINS_FP - 1)
                    hist[gy, gx] += 1.0
            agg = by[("HRSID", REGION_LABEL[reg], cond, m)]
            hist = hist / max(agg["n_images"], 1)
            grids[(mi, ci)] = hist
            vmax = max(vmax, float(hist.max()))
    vmax = max(vmax, 1e-6)
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)
    fig, axes = plt.subplots(len(VIS4), len(cols), figsize=(13.8, 12.0))
    im = None
    for mi, m in enumerate(VIS4):
        for ci, (reg, cond) in enumerate(cols):
            ax = axes[mi, ci]
            hist = grids[(mi, ci)]
            masked = np.ma.masked_less_equal(hist, 1e-9)
            im = ax.imshow(masked, cmap="inferno", norm=norm, origin="upper",
                           extent=[0, 1, 1, 0], aspect="equal", interpolation="nearest")
            ax.set_xlim(0, 1); ax.set_ylim(1, 0)
            ag = by[("HRSID", REGION_LABEL[reg], cond, m)]
            if cond == "clean":
                txt = f"FPPI {ag['fppi']:.2f}"
            else:
                txt = f"FPPI {ag['fppi']:.2f}  firing {ag['firing_pct']:.1f}%"
            label_box(ax, txt, fontsize=7.7)
            if mi == 0:
                ax.set_title(col_titles[ci] + f"\n(n={ag['n_images']})", pad=5, linespacing=1.05)
            if ci == 0:
                ax.set_ylabel(f"{m}\n(y: image row, x: column)", fontsize=8.2, linespacing=1.3)
            else:
                ax.set_yticklabels([])
            if mi == len(VIS4) - 1:
                ax.set_xlabel("Normalized image x", fontsize=8)
            else:
                ax.set_xticklabels([])
            if ci != 0:
                ax.set_yticks([])
            ax.tick_params(labelsize=7)
    fig.subplots_adjust(left=0.09, right=0.91, top=0.91, bottom=0.06, wspace=0.05, hspace=0.13)
    cax = fig.add_axes([0.928, 0.18, 0.014, 0.64])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label("FP centres per image\n(normalized-coordinate bin, sqrt scale)", fontsize=8.2)
    return fig, "fig22_sota_spatial_fp_heatmaps"


def main():
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    datasets, stats = compute_all()

    # Validate full-set totals against the published unified results.
    sota_csv = list(csv.DictReader((CODE / "runs" / "sota" / "sota_comparison.csv").open(encoding="utf-8-sig")))
    cmp_rows = {r["method"]: r for r in sota_csv}
    print("Validation of aggregate totals against sota_comparison.csv:")
    for m in ALLM:
        key = {"Host": "Host (RF-DETR-N)", "SP-DETR-N": "SP-DETR-N (PV)"}.get(m, m)
        if key not in cmp_rows:
            key = {"Host": "Host", "SP-DETR-N": "SP-DETR-N"}.get(m, m)
        if key not in cmp_rows:
            print("  skip compare", m, "keys:", list(cmp_rows)[:3]); continue
        r = cmp_rows[key]
        for cond, field in [("clean", "ssdd_clean_fppi"), ("inj", "ssdd_inj_fppi")]:
            agg = [stats[("SSDD", cond, fn, m)] for fn in datasets["SSDD"][cond]["files"]]
            fppi = sum(x["fp"] for x in agg) / len(agg)
            print(f"  {m:10s} SSDD {cond:5s} FPPI={fppi:.4f} csv={float(r[field]):.4f}")

    # 1) Representative-case stats CSV (all 11 methods, clean + injected).
    rows = []
    for case in CASES:
        ds, fn = case["dataset"], case["filename"]
        for cond in ("clean", "inj"):
            info = datasets[ds][cond]["files"][fn]
            reg, lf = region_of(info)
            for m in ALLM:
                s = stats[(ds, cond, fn, m)]
                rows.append([ds, REGION_LABEL[reg], f"{lf:.6f}", fn, info["width"], info["height"], cond,
                             s["n_gt"], s["n_art"], m, FAMILY[m], PARAMS[m], s["n_det"], s["tp"], s["fp"],
                             s["fn"], s["fired"], round(100.0 * s["fired"] / max(s["n_art"], 1), 2)])
    write_csv(DATA / "fig18_19_sota_representative_cases.csv",
              ["dataset", "region", "land_frac", "filename", "width", "height", "condition",
               "n_gt", "n_art", "method", "family", "params_m", "n_det", "tp", "fp", "fn",
               "fired_art", "firing_pct"], rows)

    # 2) Regional metrics CSV (all 11 methods, near / off, clean / inj, both datasets).
    reg_rows = []
    for ds in ("SSDD", "HRSID"):
        for reg in ("near", "off"):
            for cond in ("clean", "inj"):
                for m in ALLM:
                    ag = aggregate(stats, datasets, ds, reg, cond, m)
                    reg_rows.append(dict(dataset=ds, region=REGION_LABEL[reg], condition=cond, method=m,
                                         family=FAMILY[m], params_m=PARAMS[m],
                                         n_images=ag["n_images"], n_gt=ag["n_gt"], n_art=ag["n_art"],
                                         n_det=ag["n_det"], tp=ag["tp"], fp=ag["fp"],
                                         fppi=round(ag["fppi"], 4), fired=ag["fired"],
                                         firing_pct=round(ag["firing_pct"], 2),
                                         recall_proxy=round(ag["recall_proxy"], 4)))
    write_csv(DATA / "fig21_sota_regional_metrics.csv",
              ["dataset", "region", "condition", "method", "family", "params_m", "n_images", "n_gt",
               "n_art", "n_det", "tp", "fp", "fppi", "fired", "firing_pct", "recall_proxy"],
              [[r[k] for k in ("dataset", "region", "condition", "method", "family", "params_m", "n_images",
                               "n_gt", "n_art", "n_det", "tp", "fp", "fppi", "fired", "firing_pct",
                               "recall_proxy")] for r in reg_rows])

    # 3) Heat-map case metadata + density summaries.
    heat_rows = []
    for case in HEAT_ROWS:
        ds, cond, fn = case["dataset"], case["condition"], case["filename"]
        img = load_gray(ds, cond, fn)
        reg, lf = region_of(datasets[ds][cond]["files"][fn])
        for m in VIS4:
            s = stats[(ds, cond, fn, m)]
            fld = gaussian_field(img.shape, s["dets"])
            heat_rows.append([ds, REGION_LABEL[reg], f"{lf:.6f}", fn, cond, m, s["n_det"], s["tp"],
                              s["fp"], s["fired"], s["arts"], round(float(fld.max()), 5),
                              round(float(fld.sum()), 5)])
    write_csv(DATA / "fig20_sota_heatmap_panels.csv",
              ["dataset", "region", "land_frac", "filename", "condition", "method", "n_det", "tp", "fp",
               "fired_art", "n_art", "density_max", "density_sum"], heat_rows)

    # 4) Spatial FP summary CSV.
    spatial_rows = []
    for m in VIS4:
        for reg in ("near", "off"):
            for cond in ("clean", "inj"):
                ag = next(r for r in reg_rows if r["dataset"] == "HRSID" and r["region"] == REGION_LABEL[reg]
                          and r["condition"] == cond and r["method"] == m)
                spatial_rows.append(["HRSID", REGION_LABEL[reg], cond, m, ag["n_images"], ag["fp"], ag["fppi"],
                                     ag["fired"], ag["firing_pct"], BINS_FP])
    write_csv(DATA / "fig22_sota_spatial_fp_summary.csv",
              ["dataset", "region", "condition", "method", "n_images", "n_fp", "fppi", "fired", "firing_pct",
               "grid_bins"], spatial_rows)

    outputs = []
    fig_specs = [("fig18_real_sar_sota_clean", lambda: render_gallery(datasets, stats, "clean")),
                 ("fig19_real_sar_sota_injected", lambda: render_gallery(datasets, stats, "inj")),
                 ("fig20_sota_detection_heatmaps", lambda: render_heatmap_cases(datasets, stats)),
                 ("fig21_sota_regional_performance_heatmaps", lambda: render_regional_matrix(reg_rows)),
                 ("fig22_sota_spatial_fp_heatmaps", lambda: render_spatial_fp(datasets, stats, reg_rows))]
    for name, fn_call in fig_specs:
        fig, fname = fn_call()
        assert fname == name
        for ext in ("png", "pdf"):
            p = OUT / f"{fname}.{ext}"
            fig.savefig(p, dpi=300 if ext == "png" else None)
            outputs.append((p, ext))
        plt.close(fig)
        print("wrote", OUT / f"{fname}.png")

    manifest = {
        "generated_by": str(Path(__file__).resolve()),
        "python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
        "settings": {"conf": CONF, "iou_tp": IOU_TP, "iou_art": IOU_ART,
                     "near_lo": NEAR_LO, "near_hi": NEAR_HI,
                     "gap_eval": "land_cache_v2.json keys width x height | filename",
                     "off": "land_frac < 0.01", "near": "0.01 <= land_frac <= 0.60",
                     "land_heavy": "land_frac > 0.60 (excluded from near/off figures)",
                     "heatmap_definition": "Gaussian splat of saved detections score>=0.3; sigma=max(10 px, 0.32*longest box side); not network attention",
                     "spatial_bins": BINS_FP},
        "outputs": [{"path": p.name, "sha256": sha256(p), "bytes": p.stat().st_size} for p, _ in outputs],
        "data": [{"path": f.name, "sha256": sha256(f), "bytes": f.stat().st_size}
                 for f in sorted(DATA.glob("fig*.csv")) if f.name.startswith(("fig18_", "fig19_", "fig20_", "fig21_", "fig22_"))],
        "sources": [],
    }
    src = [CODE / "runs" / "sota" / "sota_comparison.csv", CODE / "runs" / "fppi" / "land_cache_v2.json"]
    for ds in ("SSDD", "HRSID"):
        for cond in ("clean", "inj"):
            sd = datasets[ds][cond]["dir"]
            src += [sd / "_annotations.coco.json"]
            if cond == "inj":
                src += [sd / "artefacts.json"]
    for m in ALLM:
        for ds in ("SSDD", "HRSID"):
            for cond in ("clean", "inj"):
                src.append(det_path(m, ds, cond))
    for case in CASES:
        for cond in ("clean", "inj"):
            tag = "ssdd" if case["dataset"] == "SSDD" else "hrs200"
            src.append(SETS / f"{tag}_{cond}" / case["filename"])
    seen = set()
    for p in src:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        manifest["sources"].append({"path": str(rp), "sha256": sha256(rp), "bytes": rp.stat().st_size})
    (DATA / "fig18_22_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("manifest:", DATA / "fig18_22_manifest.json", "outputs", len(manifest["outputs"]),
          "data", len(manifest["data"]), "sources", len(manifest["sources"]))


if __name__ == "__main__":
    main()
