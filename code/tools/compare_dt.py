# -*- coding: utf-8 -*-
"""对比两份 COCO results（如板上 FP16 OM vs 本地 ORT fp32），量化检测扰动模式。

用法:
    python tools/compare_dt.py --a runs/ort_nano512_c01/coco_results.json \
                               --b runs/acl_nano512_c01/coco_results.json
"""
import argparse
import json
from collections import defaultdict


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="参照（fp32 ORT）")
    ap.add_argument("--b", required=True, help="对照（板上 OM）")
    args = ap.parse_args()

    A = json.loads(open(args.a, encoding="utf-8").read())
    B = json.loads(open(args.b, encoding="utf-8").read())
    ga, gb = defaultdict(list), defaultdict(list)
    for d in A:
        ga[d["image_id"]].append(d)
    for d in B:
        gb[d["image_id"]].append(d)

    matched_ious, matched_dscore, matched_darea = [], [], []
    unmatched_a, unmatched_b = 0, 0
    for img in sorted(set(ga) | set(gb)):
        for da in sorted(ga[img], key=lambda d: -d["score"]):
            best, best_iou = None, 0.0
            for db in gb[img]:
                v = iou_xywh(da["bbox"], db["bbox"])
                if v > best_iou:
                    best, best_iou = db, v
            if best is not None and best_iou >= 0.5:
                matched_ious.append(best_iou)
                matched_dscore.append(best["score"] - da["score"])
                ra = da["bbox"][2] * da["bbox"][3]
                rb = best["bbox"][2] * best["bbox"][3]
                matched_darea.append((rb - ra) / ra if ra > 0 else 0)
            else:
                unmatched_a += 1
        for db in gb[img]:
            if all(iou_xywh(db["bbox"], da["bbox"]) < 0.5 for da in ga[img]):
                unmatched_b += 1

    n = len(matched_ious)
    print(f"[cmp] A={len(A)} dets, B={len(B)} dets")
    print(f"[cmp] IoU>=0.5 匹配对: {n}, A 独有: {unmatched_a}, B 独有: {unmatched_b}")
    if n:
        ious = sorted(matched_ious)
        print(f"[cmp] 匹配对 IoU : mean={sum(ious)/n:.3f} "
              f"p10={ious[n//10]:.3f} p50={ious[n//2]:.3f} 完全一致(<1e-6)={sum(1 for v in ious if v > 0.999999)}")
        ds = sorted(matched_dscore)
        print(f"[cmp] 分数差(B-A): mean={sum(ds)/n:+.4f} p10={ds[n//10]:+.4f} p90={ds[n//10*9]:+.4f}")
        da = sorted(matched_darea)
        print(f"[cmp] 面积相对差: mean={sum(da)/n:+.4f} p10={da[n//10]:+.4f} p90={da[n//10*9]:+.4f}")
        hi = [v for v, s in zip(matched_ious, matched_dscore) if v < 0.99]
        if hi:
            print(f"[cmp] 框有位移的对({len(hi)}): IoU mean={sum(hi)/len(hi):.3f}")


if __name__ == "__main__":
    main()
