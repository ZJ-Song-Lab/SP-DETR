# -*- coding: utf-8 -*-
"""tokfix 修复版单图 dump 对比：与 ref 的 decode 层漂移 + 原始输出 diff。"""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "atlas"))
from acl_infer import decode_detections, split_outputs  # noqa: E402

D = CODE / "runs" / "dump_nano"
CONF = 0.3


def decode_npz(d):
    outs = [d["dets"][None], d["labels"][None]]
    dims = [list(o.shape) for o in outs]
    boxes_cwh, logits = split_outputs(outs, dims)
    xyxy, scores, cls = decode_detections(boxes_cwh, logits, (512, 512), threshold=CONF)
    return np.asarray(xyxy), np.asarray(scores), np.asarray(cls)


def main():
    ref = np.load(D / "ref.npz")
    rxy, rs, rc = decode_npz(ref)

    for tag in ("tokfix", "gather", "hp"):
        p = D / f"{tag}_out.npz"
        if not p.exists():
            continue
        d = np.load(p)
        xy, s, c = decode_npz(d)
        # 检测集匹配：按 IoU>0.5 配对
        ious = np.zeros((len(rxy), len(xy)))
        for i, rb in enumerate(rxy):
            for j, nb in enumerate(xy):
                ix = max(0, min(rb[2], nb[2]) - max(rb[0], nb[0]))
                iy = max(0, min(rb[3], nb[3]) - max(rb[1], nb[1]))
                inter = ix * iy
                union = (rb[2]-rb[0])*(rb[3]-rb[1]) + (nb[2]-nb[0])*(nb[3]-nb[1]) - inter
                ious[i, j] = inter / union if union > 0 else 0
        drifts, best_iou = [], []
        for i in range(len(rxy)):
            if ious.shape[1] == 0:
                break
            j = int(np.argmax(ious[i]))
            if ious[i, j] > 0.5:
                drifts.append(float(s[j] - rs[i]))
                best_iou.append(float(ious[i, j]))
        raw_d = np.abs(d["dets"] - ref["dets"]).max()
        raw_l = np.abs(d["labels"] - ref["labels"]).max()
        print(f"{tag:>8}: raw dets diff={raw_d:.4e} labels diff={raw_l:.4e} | "
              f"ref检测={len(rxy)} 板上检测={len(xy)} 匹配={len(drifts)} "
              f"分数漂移mean={np.mean(drifts):+.4f} IoU mean={np.mean(best_iou):.4f}")


if __name__ == "__main__":
    main()
