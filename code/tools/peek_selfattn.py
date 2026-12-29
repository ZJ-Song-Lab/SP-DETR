# -*- coding: utf-8 -*-
"""数 int8 图中名字含 self_attn/MatMul 的节点及其输入类型。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"))
g = m.graph
inits = {i.name for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

for n in g.node:
    if "self_attn/MatMul" not in (n.name or ""):
        continue
    w = n.input[1] if len(n.input) > 1 else "?"
    kind = "INIT" if w in inits else ("NODE:" + prod[w].op_type if w in prod else "?")
    # 它的输出被谁消费
    cons = [c.op_type for c in g.node if n.output[0] in c.input]
    print(f"{n.name[:66]:66s} {n.op_type:6s} W={kind:12s} cons={cons}")
