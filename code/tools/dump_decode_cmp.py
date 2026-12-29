# -*- coding: utf-8 -*-
"""decode 层面对比：单图 dump 输出在 conf 0.3 下的检测集合与分数漂移。

目的: 理解板上 OM 的掉点机制 —— 分数漂移(排序不稳) vs 检测丢失(低于阈值) vs 框漂移。
所有变体同输入(in.npz)、同 orig_wh(512,512)，相对对比有效。
"""
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR / "atlas"))
from acl_infer import decode_detections, split_outputs  # noqa: E402

D = CODE_DIR / "runs" / "dump_nano"
VARIANTS = {
    "ort_ref": D / "ref.npz",
    "om_fp32": D / "fp32_out.npz",
    "om_fp16": D / "fp16_out.npz",
    "gather_fp16": D / "gather_out.npz",
    "gather_fp32": D / "gather_fp32_out.npz",
}
WH = (512, 512)
CONF = 0.3


def decode(npz_path):
    d = np.load(npz_path)
    outs = [d["dets"][None], d["labels"][None]]  # 恢复 batch 维 (1,300,4)/(1,300,2)
    dims = [list(o.shape) for o in outs]
    boxes_cwh, logits = split_outputs(outs, dims)
    xyxy, scores, cls = decode_detections(boxes_cwh, logits, WH, threshold=CONF)
    return xyxy, np.asarray(scores), np.asarray(cls)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    decs = {}
    for name, path in VARIANTS.items():
        xyxy, scores, cls = decode(path)
        decs[name] = (xyxy, scores, cls)
        top = " ".join(f"{s:.3f}" for s in scores[:5])
        print(f"{name:12s} conf>{CONF}: {len(scores)} 个检测  top5 分数: {top}")

    ref_xyxy, ref_scores, ref_cls = decs["ort_ref"]
    print(f"\n=== 与 ort_ref 的逐检测对比（IoU>0.5 视为同一目标）===")
    for name in ("om_fp32", "om_fp16", "gather_fp16", "gather_fp32"):
        xyxy, scores, cls = decs[name]
        matched, lost, box_drift, score_drift = 0, 0, [], []
        for rb, rs in zip(ref_xyxy, ref_scores):
            best_iou, best_j = 0.0, -1
            for j, (nb, ns) in enumerate(zip(xyxy, scores)):
                v = iou(rb, nb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou > 0.5:
                matched += 1
                box_drift.append(1 - best_iou)
                score_drift.append(abs(scores[best_j] - rs))
            else:
                lost += 1
        extra = len(scores) - matched
        bd = np.mean(box_drift) if box_drift else 0.0
        sd = np.max(score_drift) if score_drift else 0.0
        sd_mean = np.mean(score_drift) if score_drift else 0.0
        print(f"{name:12s} 匹配 {matched} 丢失 {lost} 多出 {extra}  "
              f"框漂移(1-IoU)均值 {bd:.4f}  分数漂移 max {sd:.3f} / mean {sd_mean:.3f}")

    print(f"\n=== logits sigmoid 分数（decode 同款公式，2 列展平全局 top-8）===")
    for name, path in VARIANTS.items():
        d = np.load(path)
        lab = d["labels"]  # (300,2)
        sc = 1.0 / (1.0 + np.exp(-np.clip(lab, -88, 88)))
        flat = sc.reshape(-1)
        idx = np.argsort(-flat)[:8]
        top = " ".join(f"{flat[i]:.3f}(q{idx//2[i]},c{idx%2[i]})" for i in range(8))
        over = int((flat > 0.3).sum())
        print(f"{name:12s} >0.3 槽位数 {over:3d}  top8: {top}")


if __name__ == "__main__":
    main()
