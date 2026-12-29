# -*- coding: utf-8 -*-
"""补诊断: Add-bias dtype / Conv 路径 / Gemm 路径。"""
from pathlib import Path
from collections import Counter

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
g = m.graph
inits = {i.name: i for i in g.initializer}
producer = {}
for n in g.node:
    for o in n.output:
        if o:
            producer[o] = n

# Add(Dequant 前驱) 的 bias dtype 与值域
biases = []
for n in g.node:
    if n.op_type == "AscendDequant":
        p = producer.get(n.input[0])
        if p is not None and p.op_type == "Add":
            bn = p.input[1] if p.input[1] in inits else (
                p.input[0] if p.input[0] in inits else None)
            if bn:
                a = numpy_helper.to_array(inits[bn])
                biases.append((bn.split("/")[-1][:45], str(a.dtype),
                               float(a.min()), float(a.max())))
print("Add-bias 样本 (name, dtype, min, max):")
for b in biases[:8]:
    print("   ", b)
dts = Counter(b[1] for b in biases)
print("bias dtype 分布:", dict(dts), "共", len(biases))

# Conv 路径: 权重/bias dtype, 输出消费者
print("\nConv 路径:")
for n in g.node:
    if n.op_type == "Conv":
        w = n.input[1] if len(n.input) > 1 else ""
        b = n.input[2] if len(n.input) > 2 else ""
        wd = inits[w].data_type if w in inits else "?"
        bd = inits[b].data_type if b in inits else None
        cons = [c.op_type for c in g.node if n.output[0] in c.input]
        nm = (n.name or "?")[:55]
        print(f"    {nm:57s} w={wd} b={bd} -> {cons}")

# Gemm 路径
print("\nGemm 路径:")
for n in g.node:
    if n.op_type == "Gemm":
        ins = [i[:45] for i in n.input]
        cons = [c.op_type for c in g.node if n.output[0] in c.input]
        print(f"    {(n.name or '?')[:55]:57s} in={ins} -> {cons}")

# 未量化的 fp32 MatMul（6 个）是谁
print("\nfp32 MatMul (未量化):")
for n in g.node:
    if n.op_type == "MatMul":
        w = n.input[1] if len(n.input) > 1 else ""
        if w in inits and inits[w].data_type == 1:
            cons = [c.op_type for c in g.node if n.output[0] in c.input]
            print(f"    {(n.name or '?')[:55]:57s} -> {cons}")

# MatMul 输出 -> Add 的完整链确认: 是否所有 int8 MatMul 输出都经 Add 才 Dequant
mm_int8 = [n for n in g.node if n.op_type == "MatMul"
           and n.input[1] in inits and inits[n.input[1]].data_type == 3]
chain = Counter()
for n in mm_int8:
    cons = [c for c in g.node if n.output[0] in c.input]
    chain[tuple(c.op_type for c in cons)] += 1
print("\nint8 MatMul 输出消费者链:", dict(chain))
