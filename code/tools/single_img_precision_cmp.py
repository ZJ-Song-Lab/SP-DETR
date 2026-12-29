# -*- coding: utf-8 -*-
"""决定性实验: 同一输入(in.npz)下, 本地 PyTorch fp32/fp16 前向 vs 板上 OM dump 的漂移对比。

问题: 板上 OM 单图分数漂移 0.014 (0.935->0.922), 而本地 fp16 全 test 只掉 0.002 mAP。
如果本地 fp16 同图漂移远小于 0.014, 则板上存在超出标准 fp16 的算子数值问题。
"""
import sys
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR / "atlas"))
from acl_infer import decode_detections, split_outputs  # noqa: E402

from rfdetr import RFDETRNano  # noqa: E402

D = CODE_DIR / "runs" / "dump_nano"
WH = (512, 512)
CONF = 0.3


def decode_npz(d, wh=WH, conf=CONF):
    outs = [d["dets"][None], d["labels"][None]]
    dims = [list(o.shape) for o in outs]
    boxes_cwh, logits = split_outputs(outs, dims)
    return decode_detections(boxes_cwh, logits, wh, threshold=conf)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    x = np.load(D / "in.npz")["x"]  # (1,3,512,512) fp32
    ref = np.load(D / "ref.npz")
    ref_xyxy, ref_scores, _ = decode_npz(ref)
    print(f"[ref] ORT 基线: {len(ref_scores)} 个检测, 分数 {[f'{s:.3f}' for s in ref_scores]}")

    ckpt = torch.load(CODE_DIR / "remote_artifacts" / "output_nano_s7" / "checkpoint_best_total.pth",
                      map_location="cpu", weights_only=False)
    for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        model = RFDETRNano(num_classes=1, resolution=512)
        model.model.model.load_state_dict(ckpt["model"], strict=True)
        lwd = model.model.model
        lwd.eval()
        lwd.export()
        lwd.to(dtype)
        with torch.no_grad():
            dets, labels = lwd(torch.from_numpy(x).to(dtype))
        d = {"dets": dets.float().numpy()[0], "labels": labels.float().numpy()[0]}
        xyxy, scores, _ = decode_npz(d)
        top = " ".join(f"{s:.3f}" for s in scores[:3])
        print(f"[torch-{dtype_name}] {len(scores)} 个检测, 分数: {top}")
        # 与 ref 逐检测对比
        for rb, rs in zip(ref_xyxy, ref_scores):
            best = max(((iou(rb, nb), ns) for nb, ns in zip(xyxy, scores)), default=(0, 0))
            if best[0] > 0.5:
                print(f"    匹配: IoU={best[0]:.4f}  分数 {rs:.4f}->{best[1]:.4f} (漂移 {best[1]-rs:+.4f})")
            else:
                print(f"    丢失: ref 分数 {rs:.4f} 无 IoU>0.5 匹配")

    # 板上 OM 与 ref 的漂移(已知数字复核)
    for name in ("fp32_out.npz", "fp16_out.npz"):
        d = np.load(D / name)
        xyxy, scores, _ = decode_npz(d)
        for rb, rs in zip(ref_xyxy, ref_scores):
            best = max(((iou(rb, nb), ns) for nb, ns in zip(xyxy, scores)), default=(0, 0))
            if best[0] > 0.5:
                print(f"[om-{name.split('_')[0]}] IoU={best[0]:.4f}  分数 {rs:.4f}->{best[1]:.4f} (漂移 {best[1]-rs:+.4f})")
            else:
                print(f"[om-{name.split('_')[0]}] 丢失 (ref 分数 {rs:.4f})")


if __name__ == "__main__":
    main()
