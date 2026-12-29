# -*- coding: utf-8 -*-
"""诊断 int8ms.onnx 的 AscendQuant/AscendDequant 算子结构与数值语义线索。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
g = m.graph

qs = [n for n in g.node if n.op_type == "AscendQuant"]
ds = [n for n in g.node if n.op_type == "AscendDequant"]
print(f"AscendQuant: {len(qs)}, AscendDequant: {len(ds)}")

# 算子 domain
doms = {n.domain for n in qs + ds}
print(f"domains: {doms}")

# 节点示例（头 3 个 Quant + 2 个 Dequant）
for tag, nodes in (("Q", qs[:3]), ("D", ds[:2])):
    for n in nodes:
        print(f"\n--- {tag} {n.name}")
        print(f"  inputs : {list(n.input)}")
        print(f"  outputs: {list(n.output)}")
        print("  attrs  :")
        for a in n.attribute:
            if a.type == onnx.AttributeProto.FLOAT:
                print(f"    {a.name} = {a.f}")
            elif a.type == onnx.AttributeProto.INT:
                print(f"    {a.name} = {a.i}")
            elif a.type == onnx.AttributeProto.INTS:
                print(f"    {a.name} = {list(a.ints)}")
            else:
                print(f"    {a.name} = ({a.type})")

# scale initializer 数值分布（Quant 第 2 输入通常是 scale）
print("\n--- scale/offset initializer 样本")
inits = {i.name: i for i in g.initializer}
shown = 0
for n in qs:
    for iname in n.input[1:3]:
        if iname in inits and shown < 12:
            arr = numpy_helper.to_array(inits[iname])
            print(f"  {iname}: shape={arr.shape} dtype={arr.dtype} "
                  f"val={np.ravel(arr)[:3]}")
            shown += 1
if shown == 0:
    print("  (Quant 无 initializer 输入 —— scale 可能是属性或图输入)")
