# -*- coding: utf-8 -*-
"""本地 PyTorch fp32/fp16 前向的 test mAP 敏感性实验。

目的: 判别 Atlas 200I DK 上 must_keep_origin_dtype 仍掉点（fp32 OM 与
FP16 OM 结果几乎一样）的根因是否为 NPU Cube 算子（MatMul/Conv）fp16
实现的固有精度代价 —— 310B4 无 fp32 Cube kernel，"保精度"模式只保权重
存储 dtype。本地把权重与输入换成 half 前向：
  - fp16 mAP 同样掉到 ~0.48  -> 实锤 fp16 计算精度 + 微调模型低分敏感
  - fp16 mAP 仍 ~0.59        -> NPU kernel 与 ORT/PyTorch 的实现差异

对照: --dtype float 应复现 ORT 基线 0.5966（预处理/后处理复用
atlas/acl_infer.py，与 ort_baseline_eval.py 同一条 decode 链）。

用法:
    python tools/fp16_sensitivity_eval.py --dtype float --out runs/fp32_eval
    python tools/fp16_sensitivity_eval.py --dtype half  --out runs/fp16_eval
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR / "atlas"))
from acl_infer import collect_images, decode_detections, preprocess, split_outputs  # noqa: E402

from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall  # noqa: E402

VARIANTS = {
    "nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium,
    "base": RFDETRBase, "large": RFDETRLarge,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="remote_artifacts/output_nano_s7")
    ap.add_argument("--variant", default="nano", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--dtype", choices=["float", "half", "bf16"], default="half")
    ap.add_argument("--data", default="dataset_ssdd/test")
    ap.add_argument("--ann", default="dataset_ssdd/test/_annotations.coco.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()

    ckpt = torch.load(Path(a.ckpt_dir) / "checkpoint_best_total.pth",
                      map_location="cpu", weights_only=False)
    model = VARIANTS[a.variant](num_classes=1, resolution=a.resolution)
    model.model.model.load_state_dict(ckpt["model"], strict=True)
    lwd = model.model.model
    lwd.eval()
    lwd.export()  # 与 ONNX 导出同款 forward（forward_export）

    dtype = {"float": torch.float32, "half": torch.float16, "bf16": torch.bfloat16}[a.dtype]
    if dtype != torch.float32:
        lwd.to(dtype)
    print(f"[fp16eval] variant={a.variant} dtype={dtype}")

    class A:
        pass
    pa = A()
    pa.input, pa.ann, pa.max_images = a.data, a.ann, 0
    items = collect_images(pa)
    print(f"[fp16eval] {len(items)} 张")

    results = []
    t0 = time.time()
    for n, (image_id, path) in enumerate(items, 1):
        with Image.open(path) as im:
            im.load()
            orig_wh = im.size
            x = preprocess(im, a.resolution, a.resolution)
        t = torch.from_numpy(x).to(dtype)
        with torch.no_grad():
            dets, labels = lwd(t)  # (1,300,4) / (1,300,C)，与 ONNX 同契约
        dets = dets.float().numpy()
        labels = labels.float().numpy()
        dims = [list(d.shape) for d in (dets, labels)]
        boxes_cwh, logits = split_outputs([dets, labels], dims)
        xyxy, scores, cls = decode_detections(boxes_cwh, logits, orig_wh, threshold=a.conf)
        for (x1, y1, x2, y2), s, c in zip(xyxy, scores, cls):
            results.append({"image_id": image_id, "category_id": int(c),
                            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            "score": float(s)})
        if n % 10 == 0 or n == len(items):
            dt = time.time() - t0
            print(f"  [{n}/{len(items)}] {dt:.0f}s，{dt/n:.2f}s/张")

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "coco_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"[done] dtype={dtype} 检测 {len(results)} 个 -> {out_dir / 'coco_results.json'}")
    print("[done] 用 atlas/post_eval.py --dt 该文件 计算 mAP")


if __name__ == "__main__":
    main()
