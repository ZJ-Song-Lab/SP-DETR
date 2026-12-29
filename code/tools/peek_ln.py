# -*- coding: utf-8 -*-
"""重建 X_board (cv1 输入): 从 board tap + LN 权重重算 encoder 末 LN 输出."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
tap_idx = {t["tap"]: i for i, t in enumerate(meta)}

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: i for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

ln = qprod["/backbone/backbone.0/encoder/encoder/layernorm/LayerNormalization_output_0"]
print(f"LN node: [{ln.op_type}] name={ln.name}")
print(f"  inputs: {list(ln.input)}")
for nm in ln.input:
    p = qprod.get(nm)
    tag = f"[{p.op_type}]" if p is not None else ("[INIT]" if nm in qinit else "[?]")
    extra = ""
    if nm in tap_idx:
        extra = f"  <<< TAP row {tap_idx[nm]} (board key out_{tap_idx[nm]+2})"
    print(f"    {tag} {nm[:80]}{extra}")

# 也打印 Slice / Reshape_2 链的 shape 常数, 便于重建
for nm in ("ortshared_7_1_1_4_token_453", "ortshared_7_1_1_7_token_469",
           "ortshared_7_1_3_4_token_433", "ortshared_7_1_4_2_token_436"):
    if nm in qinit:
        print(f"  init {nm}: {numpy_helper.to_array(qinit[nm])}")
