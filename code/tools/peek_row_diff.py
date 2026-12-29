# -*- coding: utf-8 -*-
"""对比 row 72 (projector cv1, board 正常 R²=0.964) 与 row 73 (m.0/cv1, 崩 R²=-5.8)
的 Quant/Conv/Dequant 完整定义, 找结构差异 (属性/输入数/shape).
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

for r in (72, 73):
    tap = meta[r]["tap"]
    dq = qprod[tap]
    conv = qprod[dq.input[0]]
    q = qprod[conv.input[0]]
    print(f"\n===== row {r}: {tap} =====")
    print(f"meta row: {meta[r]}")
    for nd in (q, conv, dq):
        print(f"-- {nd.op_type}  name={nd.name}")
        for a in nd.attribute:
            print(f"   attr {a.name} = {onnx.helper.get_attribute_value(a)}")
        print(f"   inputs : {list(nd.input)}")
        print(f"   outputs: {list(nd.output)}")
    for nm in list(conv.input[1:]) + list(dq.input[1:]):
        if nm in qinit:
            arr = qinit[nm]
            print(f"   init {nm}: dtype={arr.dtype} shape={arr.shape}"
                  f"  head={np.ravel(arr)[:4]}")
    b = np.asarray(board[f"out_{r+2}"])
    print(f"   board out_{r+2}: shape={b.shape} std={b.std():.4f} "
          f"range [{b.min():.2f},{b.max():.2f}]")
