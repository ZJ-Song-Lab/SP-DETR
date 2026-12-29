# -*- coding: utf-8 -*-
"""用 board 上游 tap 重建 X_board, 重算 acc', 检验 board ?= acc' * S / 2^k.

若 R² 飙升 -> 执行忠实, 全部差异来自上游激活传导 (encoder 段的执行差异).
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

# row 72: X = /backbone/backbone.0/projector/Concat_output_0 (Transpose 输出)
tr = qprod["/backbone/backbone.0/projector/Concat_output_0"]
print(f"Transpose: in={tr.input[0]} perm={list(tr.attribute[0].ints)}")
# Transpose 的输入生产者链
up = tr.input[0]
depth = 0
while up in qprod and depth < 6:
    n = qprod[up]
    print(f"  <- [{n.op_type}] {n.name or ''} in={list(n.input)[:3]}")
    if n.op_type == "AscendDequant":
        print(f"     ^^^ 这是 tap: {up}")
        break
    up = n.input[0]
    depth += 1

# 在 board npz 中找该 tap
tap_names = {t["tap"]: i for i, t in enumerate(meta)}
if up in tap_names:
    idx = tap_names[up]
    print(f"\ntap '{up}' = meta row {idx}, board key = out_{idx+2}")
