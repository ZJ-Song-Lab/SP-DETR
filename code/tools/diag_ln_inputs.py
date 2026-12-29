# -*- coding: utf-8 -*-
"""诊断 int8ms 中 shape 缺失 LN 输入的生产链 + 在 fp32 图中找对应张量。"""
from pathlib import Path

import onnx

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
fp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))

prod = {}
for n in m.graph.node:
    for o in n.output:
        if o:
            prod[o] = n
fp_out = {}
for n in fp.graph.node:
    for o in n.output:
        if o:
            fp_out[o] = n

for X in ("/backbone/backbone.0/projector/stages.0/stages.0.0/cv2/act/Mul",
          "/transformer/GatherElements_output_0"):
    print(f"=== {X}")
    cur = X
    for depth in range(5):
        n = prod.get(cur)
        if n is None:
            print(f"  [d{depth}] {cur}  (无生产者/是输入)")
            break
        print(f"  [d{depth}] {n.op_type:14s} name={n.name}")
        print(f"         inputs={list(n.input)}")
        if cur in fp_out:
            print(f"         ^^ {cur} 在 fp32 图存在")
        nxt = n.input[0] if n.input else ""
        if not nxt:
            break
        cur = nxt
    print()

# 顺带：fp32 图中含关键词的张量名
for kw in ("stages.0.0/cv2/act", "GatherElements", "stages.0.1"):
    hits = sorted(o for o in fp_out if kw in o)
    print(f"fp32 输出张量含 '{kw}': {hits}")
