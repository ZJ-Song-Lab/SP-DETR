# -*- coding: utf-8 -*-
"""本地 onnxruntime 对照推理：用与板上 acl_infer.py 完全相同的预处理/后处理跑 SSDD test，
分离"ONNX 导出误差"与"板上 ATC/OM 误差"。两端口径一致时 mAP 差即 ATC 精度损失。

用法:
    python onnx_eval_ref.py --onnx <model.onnx> --out <dir> [--conf 0.01]

产物:
    <out>/coco_results.json   与板上同格式，随后用 post_eval.py 评估
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acl_infer import preprocess, decode_detections  # 板外 import：acl 允许为空

TEST_DIR = Path(__file__).resolve().parent.parent / "dataset_ssdd" / "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    name = inp.name
    _, _, H, W = [int(d) for d in inp.shape]  # 静态 1,3,512,512
    print(f"[onnx] input {name} {inp.shape}")

    ann = json.loads((TEST_DIR / "_annotations.coco.json").read_text(encoding="utf-8"))
    results = []
    t0 = time.time()
    for n, im in enumerate(ann["images"], 1):
        p = TEST_DIR / im["file_name"]
        with Image.open(p) as img:
            img.load()
            orig_wh = img.size
            x = preprocess(img, H, W)
        outs = sess.run(None, {name: x})
        if outs[0].shape[-1] == 4:
            boxes_cwh, logits = outs[0][0], outs[1][0]
        else:
            boxes_cwh, logits = outs[1][0], outs[0][0]
        xyxy, scores, cls = decode_detections(boxes_cwh, logits, orig_wh,
                                               threshold=a.conf,
                                               background_class_id=-1)
        for (x1, y1, x2, y2), s, c in zip(xyxy, scores, cls):
            results.append({
                "image_id": int(im["id"]),
                "category_id": int(c),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(s),
            })
        if n % 20 == 0 or n == len(ann["images"]):
            dt = time.time() - t0
            print(f"  [{n}/{len(ann['images'])}] 累计 {dt:.0f}s，检测总数 {len(results)}")

    (out_dir / "coco_results.json").write_text(
        json.dumps(results, indent=1), encoding="utf-8")
    print(f"[done] {out_dir / 'coco_results.json'}（回到本地用 post_eval.py 评估）")


if __name__ == "__main__":
    main()
