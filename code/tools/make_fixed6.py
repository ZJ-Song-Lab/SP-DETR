# -*- coding: utf-8 -*-
"""fixed6 = fixed4 + 仅 2 条崩链 (row73 m.0/cv1 <-Split, row79 cv2 <-Concat) fp32 化.

Root cause (2026-11-04 定论): ATC 对 "Split/Concat 输出 -> AscendQuant" 通路有布局 bug,
板上量化 conv 读到错误重排的激活 (等效权重 = m*Wq + 满秩噪声, LOO 验证真实).
全图 8 条量化 Conv 链中恰只有这 2 条输入来自 Split/Concat, 且恰只有它们崩
(corr 0.968/0.959, slope 0.306/0.377); 其余 6 条 (Mul/Transpose 输入) corr=1.000.

手术: rows [73, 79] 的 (AscendQuant, Conv, AscendDequant) 三件套 -> fp32 Conv.
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed5.onnx"  # 已含全部 8 链 fp32 权重? 不, 用 fp32 源图
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
OUT = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed6.onnx"

ROWS = [73, 79]  # 仅两条崩链

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

mfp = onnx.load(str(FP32))
gfp = mfp.graph
fp_inits = {i.name: i for i in gfp.initializer}
prod_fp = {}
for n in gfp.node:
    for o in n.output:
        if o:
            prod_fp[o] = n

metas = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

used = set()
for n in g.node:
    used.update(i for i in n.input if i)

n_del = n_add = 0
for r in ROWS:
    tap = metas[r]["tap"]
    dq = prod[tap]
    assert dq.op_type == "AscendDequant", (r, tap, dq.op_type)
    conv = prod[dq.input[0]]
    assert conv.op_type == "Conv", (r, tap, conv.op_type)
    q = prod[conv.input[0]]
    assert q.op_type == "AscendQuant", (r, tap)
    xin = q.input[0]

    cf = prod_fp.get(tap)
    assert cf is not None and cf.op_type == "Conv", (r, tap, cf.op_type if cf else None)
    W_name = cf.input[1]
    W = numpy_helper.to_array(fp_inits[W_name])
    Wq8 = numpy_helper.to_array(
        next(i for i in g.initializer if i.name == conv.input[1]))
    assert W.shape == Wq8.shape, (r, tap, W.shape, Wq8.shape)

    ins = [xin, f"fp32fix_{r}_W"]
    b = None
    if len(cf.input) >= 3:
        b = numpy_helper.to_array(fp_inits[cf.input[2]])
        ins.append(f"fp32fix_{r}_b")
    newn = helper.make_node(
        "Conv", ins, [tap],
        name=(cf.name or f"Conv_fp32fix_{r}") + "_fp32fix",
        **{a.name: onnx.helper.get_attribute_value(a) for a in cf.attribute})
    idx = list(g.node).index(conv)
    for n in (q, conv, dq):
        g.node.remove(n)
    g.node.insert(min(idx, len(g.node)), newn)
    g.initializer.append(numpy_helper.from_array(W, f"fp32fix_{r}_W"))
    if b is not None:
        g.initializer.append(numpy_helper.from_array(b, f"fp32fix_{r}_b"))
    n_del += 3
    n_add += 1
    print(f"row {r}: {tap.split('stages.0/')[-1][:42]:44s} "
          f"W{W.shape} b{b.shape if b is not None else None}")

# 清孤儿 initializer
used = set()
for n in g.node:
    used.update(i for i in n.input if i)
names = [i.name for i in g.initializer]
for nm in list(names):
    if nm not in used and ("_node_" in nm or nm.startswith("backbone.0.projector")):
        del g.initializer[names.index(nm)]
        names.remove(nm)

onnx.save(m, str(OUT))
print(f"\nsaved {OUT.name}: 删 {n_del} 节点加 {n_add} Conv, "
      f"nodes={len(g.node)} inits={len(g.initializer)}")
