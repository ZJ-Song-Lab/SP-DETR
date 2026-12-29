# -*- coding: utf-8 -*-
"""fixed5 = fixed4 + stages.0.0 段 8 个 int8 Conv 块 fp32 化 (混合精度)。

依据: cv1/cv2 及 m.0-m.5 六个 Conv 量化链固有 relerr 0.4-0.6 (理想int8=board),
噪声逐层累积 -> memory corr 0.77 -> proposal/ref_point -> decoder 全链崩。
板上执行忠实 (corr_ba≈corr), 是 PTQ 校准粒度问题, 不可图内修复 -> fp32 化该段。

手术: 对 tap meta rows 72-79 的 8 条链:
  删 (AscendQuant, Conv, AscendDequant) 三件套
  加 fp32 Conv: input=[Quant输入, W_fp32, b_fp32] -> Dequant 输出名 (tap 名)
  W/b 从 fp32 图同名 tap 的生产者 Conv 提取。
"""
import copy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
OUT = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed5.onnx"

ROWS = list(range(72, 80))  # stages.0.0 的 8 条 Conv 链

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

    # fp32 图同 tap 名的生产者 Conv (本图 8 条链 Conv 均无 bias, len(input)==2)
    cf = prod_fp.get(tap)
    assert cf is not None and cf.op_type == "Conv", (r, tap, cf.op_type if cf else None)
    W_name = cf.input[1]
    W = numpy_helper.to_array(fp_inits[W_name])
    Wq8 = numpy_helper.to_array(
        next(i for i in g.initializer if i.name == conv.input[1]))
    assert W.shape == Wq8.shape, (r, tap, W.shape, Wq8.shape)

    # 新 fp32 Conv 节点 (属性用 fp32 图的)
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
          f"W{W.shape} b{b.shape if b is not None else None} <- {W_name.split('.')[-2:]}")

# 清孤儿 initializer (int8 权重 / scale, 删后无引用)
drop = [i.name for i in g.initializer if i.name not in used and
        ("_node_" in i.name or i.name.startswith("backbone.0.projector"))]
# 重新计算 used (手术后的图)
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
