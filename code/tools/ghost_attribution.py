# -*- coding: utf-8 -*-
"""鬼影归因分析（M0-1 人工检视的自动化替代，N1/ACM 的动机实验）。

问题：基线检测器（SSDD 微调 RF-DETR）在物理合成的 SAR 伪影上会不会误报为船？

输入是一对（clean / injected）同图推理结果 + 鬼影 GT（artefacts.json，注入位置已知），
输出三个核心指标：
  1. ghost_firing_rate  每个注入伪影被当作船检出（IoU≥art_iou 且与物理GT IoU<gt_iou）的比例
  2. FPPI delta         注入前后每图虚警数变化
  3. fp_artefact_frac   注入集上的 FP 中，可归因到伪影框（IoU≥art_iou）的比例

用法:
    python tools/ghost_attribution.py --gt runs/ghost_evalset/ssdd_inj/_annotations.coco.json \
        --dt runs/ghost_evalset/ort_ssdd_inj/coco_results.json \
        --dt_clean runs/ghost_evalset/ort_ssdd_clean/coco_results.json \
        --arts runs/ghost_evalset/ssdd_inj/artefacts.json --out runs/ghost_evalset/attr_ssdd.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def iou_matrix(d: np.ndarray, g: np.ndarray) -> np.ndarray:
    if len(d) == 0 or len(g) == 0:
        return np.zeros((len(d), len(g)))
    ix1 = np.maximum(d[:, 0][:, None], g[:, 0][None])
    iy1 = np.maximum(d[:, 1][:, None], g[:, 1][None])
    ix2 = np.minimum(d[:, 2][:, None], g[:, 2][None])
    iy2 = np.minimum(d[:, 3][:, None], g[:, 3][None])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    da = np.clip(d[:, 2] - d[:, 0], 0, None) * np.clip(d[:, 3] - d[:, 1], 0, None)
    ga = np.clip(g[:, 2] - g[:, 0], 0, None) * np.clip(g[:, 3] - g[:, 1], 0, None)
    return inter / np.clip(da[:, None] + ga[None] - inter, 1e-9, None)


def to_xyxy(b):
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(b) == 0:
        return b
    return np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]], 1)


def load_dets(path, conf):
    dts = json.loads(Path(path).read_text(encoding="utf-8"))
    by_img = {}
    for d in dts:
        if d["score"] >= conf:
            by_img.setdefault(d["image_id"], []).append(
                [d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2],
                 d["bbox"][1] + d["bbox"][3], d["score"]])
    return {k: np.array(v).reshape(-1, 5) for k, v in by_img.items()}


def fpi(dets_by_img, gt_by_img, iou_t):
    n_img = len(gt_by_img)
    n_fp = 0
    for iid, g in gt_by_img.items():
        d = dets_by_img.get(iid, np.zeros((0, 5)))
        if not len(d):
            continue
        if not len(g):
            n_fp += len(d)
            continue
        ious = iou_matrix(d[:, :4], g)
        n_fp += int((ious.max(axis=1) < iou_t).sum())
    return n_fp / max(n_img, 1), n_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--dt", required=True, help="injected 上的 results")
    ap.add_argument("--dt_clean", required=True, help="clean 上的 results")
    ap.add_argument("--arts", required=True, help="artefacts.json（注入GT）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--gt_iou", type=float, default=0.5)
    ap.add_argument("--art_iou", type=float, default=0.3)
    a = ap.parse_args()

    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    arts = json.loads(Path(a.arts).read_text(encoding="utf-8"))
    gt_by_img, f2id = {}, {}
    for img in gt["images"]:
        f2id[img["file_name"]] = img["id"]
        gt_by_img[img["id"]] = []
    for ann in gt["annotations"]:
        gt_by_img[ann["image_id"]].append(ann["bbox"])
    gt_by_img = {k: to_xyxy(v) for k, v in gt_by_img.items()}

    dts = load_dets(a.dt, a.conf)
    dts_clean = load_dets(a.dt_clean, a.conf)

    # 1) 每伪影 firing rate（按 kind 分列）
    fired = {"ghost": [0, 0], "sidelobe": [0, 0], "ALL": [0, 0]}
    for fname, rec in arts["images"].items():
        iid = f2id.get(fname)
        if iid is None:
            continue
        d = dts.get(iid, np.zeros((0, 5)))
        g = gt_by_img[iid]
        for box, kind in zip(rec["boxes"], rec["kinds"]):
            ab = np.array(box, dtype=np.float64).reshape(1, 4)
            hit = False
            if len(d):
                iou_art = iou_matrix(d[:, :4], ab)[:, 0]
                iou_gt = iou_matrix(d[:, :4], g).max(axis=1) if len(g) else np.zeros(len(d))
                hit = bool(((iou_art >= a.art_iou) & (iou_gt < a.gt_iou)).any())
            for k in (kind, "ALL"):
                if k not in fired:
                    fired[k] = [0, 0]
                fired[k][1] += 1
                fired[k][0] += int(hit)

    # 2/3) FPPI delta + FP 归因（IoU 归因为主，近距(≤1.5×伪影对角线)为辅）+ 新发 FP 分析
    fppi_inj, n_img = fpi(dts, gt_by_img, a.gt_iou)
    fppi_clean, _ = fpi(dts_clean, gt_by_img, a.gt_iou)
    id2f = {i: f for f, i in f2id.items()}
    n_fp = n_on_art = n_near = n_new = n_new_attr = 0

    def art_proximity(dj, ab):
        """(是否IoU≥art_iou命中, 最近中心距/伪影对角线)。"""
        iou_hit = bool((iou_matrix(dj[None], ab)[0] >= a.art_iou).any())
        c = np.array([(dj[0] + dj[2]) / 2, (dj[1] + dj[3]) / 2])
        ac = np.stack([(ab[:, 0] + ab[:, 2]) / 2, (ab[:, 1] + ab[:, 3]) / 2], 1)
        diag = np.sqrt(np.clip((ab[:, 2] - ab[:, 0]) * (ab[:, 3] - ab[:, 1]), 1.0, None))
        return iou_hit, float((np.linalg.norm(ac - c, axis=1) / diag).min())

    for iid, g in gt_by_img.items():
        d = dts.get(iid, np.zeros((0, 5)))
        if not len(d):
            continue
        if len(g):
            fp = iou_matrix(d[:, :4], g).max(axis=1) < a.gt_iou
        else:
            fp = np.ones(len(d), bool)
        n_fp += int(fp.sum())
        dc = dts_clean.get(iid, np.zeros((0, 5)))
        ab = np.asarray(arts["images"].get(id2f[iid], {}).get("boxes", []),
                        dtype=np.float64).reshape(-1, 4)
        for j in np.where(fp)[0]:
            dj = d[j, :4]
            iou_hit = near_d = None
            if len(ab):
                iou_hit, near_d = art_proximity(dj, ab)
                if iou_hit:
                    n_on_art += 1
                elif near_d <= 1.5:
                    n_near += 1
            is_new = len(dc) == 0 or iou_matrix(dj[None], dc[:, :4]).max() < a.art_iou
            if is_new:
                n_new += 1
                if iou_hit or (near_d is not None and near_d <= 1.5):
                    n_new_attr += 1

    out = {
        "conf": a.conf, "n_images": n_img, "n_artefacts_total": fired["ALL"][1],
        "ghost_firing_rate": {k: {"fired": v[0], "total": v[1],
                                   "rate": round(v[0] / max(v[1], 1), 4)}
                              for k, v in fired.items()},
        "FPPI_clean": round(fppi_clean, 4), "FPPI_injected": round(fppi_inj, 4),
        "FPPI_delta": round(fppi_inj - fppi_clean, 4),
        "n_fp_injected": n_fp, "n_fp_on_artefact_iou": n_on_art,
        "n_fp_near_artefact_1.5x": n_near,
        "fp_artefact_frac": round((n_on_art + n_near) / max(n_fp, 1), 4),
        "n_new_fp": n_new, "n_new_fp_attributed": n_new_attr,
        "new_fp_attributed_frac": round(n_new_attr / max(n_new, 1), 4),
    }
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
