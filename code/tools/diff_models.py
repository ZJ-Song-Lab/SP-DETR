# -*- coding: utf-8 -*-
"""diff fixed2 vs ln11: 提取 MatMul_4 (decoder/linear1) 的 fp32 替换手术模式。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
A = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"
B = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed2.onnx"

ma = onnx.load(str(A))
mb = onnx.load(str(B))
ga, gb = ma.graph, mb.graph

na = {n.name: n for n in ga.node}
nb = {n.name: n for n in gb.node}
only_a = [k for k in na if k not in nb]
only_b = [k for k in nb if k not in na]
print(f"节点: A={len(na)} B={len(nb)}  仅A有={len(only_a)}  仅B有={len(only_b)}")
for k in only_a:
    n = na[k]
    print(f"  -A [{n.op_type}] {k}  in={list(n.input)} out={list(n.output)}")
for k in only_b:
    n = nb[k]
    print(f"  +B [{n.op_type}] {k}  in={list(n.input)} out={list(n.output)}")

ia = {i.name for i in ga.initializer}
ib = {i.name for i in gb.initializer}
in_a_only = sorted(ia - ib)
in_b_only = sorted(ib - ia)
print(f"\ninitializer: 仅A={in_a_only}\n             仅B={in_b_only}")
for nm in in_b_only:
    t = next(i for i in gb.initializer if i.name == nm)
    arr = numpy_helper.to_array(t)
    print(f"  +B init {nm}: dtype={arr.dtype} shape={arr.shape} "
          f"min={arr.min():.4g} max={arr.max():.4g}" if arr.size else f"  +B init {nm}: empty")

# A/B 间同名节点差异
diff_nodes = []
for k in na:
    if k in nb:
        x, y = na[k], nb[k]
        if (x.op_type != y.op_type or list(x.input) != list(y.input)
                or list(x.output) != list(y.output)):
            diff_nodes.append((x, y))
print(f"\n同名节点差异: {len(diff_nodes)}")
for x, y in diff_nodes:
    print(f"  A [{x.op_type}] in={list(x.input)} out={list(x.output)}")
    print(f"  B [{y.op_type}] in={list(y.input)} out={list(y.output)}")
    print()

# 修改过的 initializer 值
same_init = ia & ib
va = {i.name: numpy_helper.to_array(i) for i in ga.initializer}
vb = {i.name: numpy_helper.to_array(i) for i in gb.initializer}
ch = []
for nm in same_init:
    a, b_ = va[nm], vb[nm]
    if a.shape != b_.shape or not np.array_equal(a, b_):
        ch.append(nm)
print(f"值变化的 initializer: {len(ch)}")
for nm in ch[:20]:
    a, b_ = va[nm], vb[nm]
    print(f"  {nm}: A{a.shape}->{b_.shape} maxdiff="
          f"{np.abs(a - b_).max() if a.shape == b_.shape and a.size else 'shape'}")
