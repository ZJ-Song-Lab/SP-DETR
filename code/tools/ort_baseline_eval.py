# -*- coding: utf-8 -*-
"""本地用 ONNX Runtime 跑 RF-DETR ONNX，生成与板上 acl_infer.py 同契约的 COCO results。

目的: M0-3 对齐验证的对照组 —— 与板上 OM 输出用完全相同的预处理/后处理
（复用 atlas/acl_infer.py 的 preprocess / decode_detections，acl 缺席时该模块可导入），
mAP 差异即可归因于 ATC 转换而非前后处理。

用法:
    python tools/ort_baseline_eval.py --onnx runs/onnx_official/rfdetr-nano.onnx \
        --data dataset_ssdd/test --ann dataset_ssdd/test/_annotations.coco.json \
        --out runs/ort_baseline
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR / "atlas"))
from acl_infer import collect_images, decode_detections, preprocess, split_outputs  # noqa: E402

import onnxruntime as ort  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--data", required=True, help="图片目录")
    ap.add_argument("--ann", required=True, help="COCO 标注 json")
    ap.add_argument("--out", default="runs/ort_baseline")
    ap.add_argument("--conf", type=float, default=0.3)
    args = ap.parse_args()

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    _, _, height, width = inp.shape
    out_names = [o.name for o in sess.get_outputs()]
    print(f"[ort] 输入 {inp.name} 1x3x{height}x{width}，输出 {out_names}")

    class A:  # 适配 collect_images 的匿名参数
        pass
    a = A()
    a.input, a.ann, a.max_images = args.data, args.ann, 0
    items = collect_images(a)
    print(f"[ort] 共 {len(items)} 张")

    results = []
    t0 = time.time()
    for n, (image_id, path) in enumerate(items, 1):
        with Image.open(path) as im:
            im.load()
            orig_wh = im.size
            x = preprocess(im, height, width)
        outs = sess.run(out_names, {inp.name: x})
        # 形状对齐 acl_infer 的 infer 输出（带 batch 维）
        dims = [[int(d) for d in o.shape] for o in outs]
        boxes_cwh, logits = split_outputs([o for o in outs], dims)
        xyxy, scores, cls = decode_detections(boxes_cwh, logits, orig_wh, threshold=args.conf)
        for (x1, y1, x2, y2), s, c in zip(xyxy, scores, cls):
            results.append({"image_id": image_id, "category_id": int(c),
                            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                            "score": float(s)})
        if n % 10 == 0 or n == len(items):
            dt = time.time() - t0
            print(f"  [{n}/{len(items)}] {dt:.0f}s，{dt/n:.2f}s/张")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "coco_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"[done] {len(results)} 个检测 -> {out_dir/'coco_results.json'}")
    print("[done] 用 atlas/post_eval.py --dt 该文件 计算 mAP，与板上结果对比")


if __name__ == "__main__":
    main()
