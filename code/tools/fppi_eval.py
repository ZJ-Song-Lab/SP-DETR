# -*- coding: utf-8 -*-
"""FPPI（每图虚警数）评估协议 + 近岸/远岸自动划分（论文 4.1 指标，N1 的业务指标）。

定义:
    FP  = score ≥ conf 且与任何 GT 的 IoU < iou_thresh 的检测
    FPPI = 该子集总 FP 数 / 子集图像数
    近岸/远岸划分（自动 land-mask，替代人工标注）:
        32×32 分块均值 -> 对块均值图 Otsu 二值化 -> land_frac = 亮块占比。
        0.01 ≤ land_frac ≤ 0.60 判近岸，< 0.01 远岸，> 0.60 重陆。
        （物理依据：SAR 陆地后向散射强于海面，近岸场景必含成片亮区；
          分块均值对海杂波散斑鲁棒——逐像素 Otsu 会把杂波劈成亮类而失效）

用法:
    python tools/fppi_eval.py --gt dataset_ssdd/test/_annotations.coco.json \
        --dt runs/atlas_m1_fp16/results_m1_nano/coco_results.json \
        --img_dir dataset_ssdd/test --out runs/fppi/m1_nano_fp16 --conf 0.3

输出: out/summary.json + out/per_image.csv；land_frac 缓存 runs/fppi/land_cache.json
（缓存按 file_name 键控，跨模型复用，改参数用 --cache 指新路径）。
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def land_fraction(img_path: Path, block: int = 32) -> float | None:
    """陆块占比（分块均值 Otsu）。

    SAR 图整体极暗（HRSID 背景灰度 ~10-20），逐像素 Otsu 会把海杂波劈成亮类、
    斑点状陆地在开运算后被打散——失效。改为 32×32 块均值后再 Otsu：
    海杂波块均值≈全图均值，陆地块显著更亮，且对散斑鲁棒。
    """
    im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    h, w = im.shape
    bh, bw = h // block, w // block
    if bh < 2 or bw < 2:
        return 0.0
    bm = im[:bh * block, :bw * block].reshape(bh, block, bw, block).mean(axis=(1, 3)).ravel()
    t, _ = cv2.threshold(bm.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float((bm > t).mean())


def iou_matrix(d: np.ndarray, g: np.ndarray) -> np.ndarray:
    """xyxy -> (N,M) IoU。"""
    if len(d) == 0 or len(g) == 0:
        return np.zeros((len(d), len(g)))
    dx1, dy1, dx2, dy2 = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    gx1, gy1, gx2, gy2 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    ix1 = np.maximum(dx1[:, None], gx1[None])
    iy1 = np.maximum(dy1[:, None], gy1[None])
    ix2 = np.minimum(dx2[:, None], gx2[None])
    gy2_ = np.minimum(dy2[:, None], gy2[None])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(gy2_ - iy1, 0, None)
    inter = iw * ih
    da = np.clip(dx2 - dx1, 0, None) * np.clip(dy2 - dy1, 0, None)
    ga = np.clip(gx2 - gx1, 0, None) * np.clip(gy2 - gy1, 0, None)
    return inter / np.clip(da[:, None] + ga[None] - inter, 1e-9, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="COCO GT json")
    ap.add_argument("--dt", required=True, help="COCO results json（coco_results.json）")
    ap.add_argument("--img_dir", required=True, help="图片目录（land-mask 用）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--cache", default="runs/fppi/land_cache_v2.json")
    ap.add_argument("--near-lo", type=float, default=0.01)
    ap.add_argument("--near-hi", type=float, default=0.60)
    a = ap.parse_args()

    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    dts = json.loads(Path(a.dt).read_text(encoding="utf-8"))
    img_dir = Path(a.img_dir)

    cache_path = Path(a.cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    anns_by_img: dict[int, list] = {}
    for ann in gt["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
    dts_by_img: dict[int, list] = {}
    for d in dts:
        if d["score"] >= a.conf:
            dts_by_img.setdefault(d["image_id"], []).append(d)

    rows = []
    subsets = {"all": [0, 0, 0, 0], "near": [0, 0, 0, 0], "off": [0, 0, 0, 0],
               "land_heavy": [0, 0, 0, 0]}  # [n_img, n_det, n_fp, n_gt_hit/n_gt]
    gt_total = gt_hit = 0

    for img in gt["images"]:
        iid, fname = img["id"], img["file_name"]
        # 键含尺寸：clean/injected 同名同尺寸可复用同一 land_frac（切分对齐），
        # 不同数据集同名不同尺寸不冲突
        key = f"{img.get('width')}x{img.get('height')}|{fname}"
        if key not in cache:
            lf = land_fraction(img_dir / fname)
            cache[key] = lf
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
        lf = cache[key]
        if lf is None:
            print(f"[warn] 读图失败 {fname}，跳过")
            continue

        g = anns_by_img.get(iid, [])
        gboxes = np.array([[*bb["bbox"]] for bb in g], dtype=np.float32).reshape(-1, 4)
        if len(gboxes):
            gboxes = np.stack([gboxes[:, 0], gboxes[:, 1],
                               gboxes[:, 0] + gboxes[:, 2], gboxes[:, 1] + gboxes[:, 3]], 1)
        d = dts_by_img.get(iid, [])
        dboxes = np.array([[*dd["bbox"]] for dd in d], dtype=np.float32).reshape(-1, 4)
        if len(dboxes):
            dboxes = np.stack([dboxes[:, 0], dboxes[:, 1],
                               dboxes[:, 0] + dboxes[:, 2], dboxes[:, 1] + dboxes[:, 3]], 1)

        ious = iou_matrix(dboxes, gboxes)
        if len(dboxes) and not len(gboxes):
            fp_mask = np.ones(len(dboxes), bool)
        elif len(dboxes):
            fp_mask = ious.max(axis=1) < a.iou
        else:
            fp_mask = np.zeros(0, bool)
        n_fp = int(fp_mask.sum())
        gt_total += len(g)
        if ious.size:
            gt_hit += int((ious.max(axis=0) >= a.iou).sum())

        near = a.near_lo <= lf <= a.near_hi
        sub = "near" if near else ("off" if lf < a.near_lo else "land_heavy")
        for s in ("all", sub):
            subsets[s][0] += 1
            subsets[s][1] += len(dboxes)
            subsets[s][2] += n_fp
            subsets[s][3] += 0  # 占位
        rows.append({"image_id": iid, "file": fname, "land_frac": round(lf, 4),
                     "subset": sub, "n_gt": len(g), "n_det": len(dboxes), "n_fp": n_fp})

    summary = {"conf": a.conf, "iou_thresh": a.iou, "n_images": len(rows),
               "gt_recall_proxy": round(gt_hit / max(gt_total, 1), 4),
               "subsets": {}}
    for s, (ni, nd, nf, _) in subsets.items():
        if ni == 0:
            continue
        summary["subsets"][s] = {
            "n_images": ni, "dets_per_img": round(nd / ni, 3), "FPPI": round(nf / ni, 4),
            "n_det": nd, "n_fp": nf}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
