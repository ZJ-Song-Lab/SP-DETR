# -*- coding: utf-8 -*-
"""检查 AscendDequant / AscendQuant 全部属性, 寻找 per-chain shift。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"))
g = m.graph

from collections import Counter

for opt in ("AscendQuant", "AscendDequant"):
    print(f"===== {opt} =====")
    attr_sets = Counter()
    dtypes = Counter()
    for n in g.node:
        if n.op_type != opt:
            continue
        key = tuple(sorted(a.name for a in n.attribute))
        attr_sets[key] += 1
        for a in n.attribute:
            if a.type == onnx.AttributeProto.INT:
                dtypes[(a.name, "int")] = Counter()  # placeholder
    print("属性名组合:", dict(attr_sets))
    # 打印前 3 个节点的完整属性
    shown = 0
    for n in g.node:
        if n.op_type != opt or shown >= 3:
            continue
        print(f"-- {n.name[:70]}")
        for a in n.attribute:
            if a.type == onnx.AttributeProto.FLOAT:
                print(f"   {a.name} (f) = {a.f}")
            elif a.type == onnx.AttributeProto.INT:
                print(f"   {a.name} (i) = {a.i}")
            elif a.type == onnx.AttributeProto.INTS:
                print(f"   {a.name} (ints) = {list(a.ints)}")
            elif a.type == onnx.AttributeProto.TENSOR:
                print(f"   {a.name} (tensor) = {numpy_helper.to_array(a.t)}")
            else:
                print(f"   {a.name} type={a.type}")
        shown += 1

# Dequant S 的 dtype 分布
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n
print("===== Dequant S initializer dtype =====")
dts = Counter()
for n in g.node:
    if n.op_type == "AscendDequant":
        ii = inits.get(n.input[1])
        if ii is None:
            dts["missing"] += 1
        else:
            dts[(ii.data_type, np.size(numpy_helper.to_array(ii)))] += 1
print(dict(dts))
