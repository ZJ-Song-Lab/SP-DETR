# -*- coding: utf-8 -*-
"""dump stages.0.0 区域拓扑: Split/Concat 定义与 8 条链的输入来源."""
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

print("== 8 条链的输入来源 ==")
for r in range(72, 80):
    tap = meta[r]["tap"]
    dq = qprod[tap]
    conv = qprod[dq.input[0]]
    qn = qprod[conv.input[0]]
    xin = qn.input[0]
    src = qprod.get(xin)
    srctype = src.op_type if src is not None else "graph-input/init"
    W = numpy_helper.to_array(next(i for i in gq.initializer if i.name == conv.input[1]))
    name = tap.split("stages.0.0/")[-1].split("/conv")[0]
    print(f"row {r}: {name:12s} W{W.shape}  quant输入={xin.split('/')[-1][:45]:45s} <- {srctype}")

print("\n== Split / Concat 节点定义 ==")
for n in gq.node:
    if n.op_type in ("Split", "Concat") and "projector" in (n.name or ""):
        print(f"{n.op_type} name={n.name}")
        print(f"  inputs : {[i.split('/')[-1][:40] for i in n.input]}")
        print(f"  outputs: {[o.split('/')[-1][:40] for o in n.output]}")
        for a in n.attribute:
            print(f"  attr {a.name} = {onnx.helper.get_attribute_value(a)}")

# 全图还有多少条量化链的输入来自 Split/Concat (fixed4 全模型)
print("\n== 全图: AscendQuant 输入来自 Split/Concat 的量化链 ==")
cnt = tot = 0
for n in gq.node:
    if n.op_type != "AscendQuant":
        continue
    # 找它喂的 conv
    consumer = [m for m in gq.node if n.output[0] in m.input]
    if not consumer or consumer[0].op_type != "Conv":
        continue
    src = qprod.get(n.input[0])
    if src is not None and src.op_type in ("Split", "Concat"):
        cnt += 1
        print(f"  {n.name[:90]}  <- {src.op_type}")
    tot += 1
print(f"共 {tot} 条量化 Conv 链, 其中 {cnt} 条输入来自 Split/Concat")
