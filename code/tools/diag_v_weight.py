# -*- coding: utf-8 -*-
"""厘清 MatMul_4 的权重: int8 initializer 'Reshape_5_output_0_88' vs fp32 动态 V。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"))
gq = mq.graph
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

name = "/transformer/decoder/layers.0/self_attn/Reshape_5_output_0_88"
print("int8 图中生产者:", qprod.get(name))
for i in gq.initializer:
    if i.name == name:
        a = numpy_helper.to_array(i)
        print(f"int8 initializer: dtype={a.dtype} shape={a.shape} "
              f"range=[{a.min()},{a.max()}]")

# 谁消费它
for n in gq.node:
    if name in n.input:
        print("消费者:", n.op_type, n.name[:70], "inputs:", [s[-40:] for s in n.input])

# fp32 图: Reshape_5 节点 + MatMul_4 输入
mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp = mfp.graph
fprod = {}
for n in gfp.node:
    for o in n.output:
        if o:
            fprod[o] = n
r5 = fprod.get("/transformer/decoder/layers.0/self_attn/Reshape_5_output_0")
print("\nfp32 图 Reshape_5 生产者:", r5.op_type if r5 else None,
      "inputs:", [s[-45:] for s in r5.input] if r5 else None)
# fp32 MatMul_4 的 W 是 initializer 吗?
fpinits = {i.name for i in gfp.initializer}
mm4 = None
for n in gfp.node:
    if n.name == "/transformer/decoder/layers.0/self_attn/MatMul_4":
        mm4 = n
        break
w = mm4.input[1]
print("fp32 MatMul_4 W:", w[-50:], "is_init:", w in fpinits)
if w in fpinits:
    for i in gfp.initializer:
        if i.name == w:
            a = numpy_helper.to_array(i)
            print(f"  fp32 initializer: {a.dtype} {a.shape}")

# 对比: int8 W 与 fp32 W 数值关系(是否同源)
if w in fpinits:
    Wf = None
    for i in gfp.initializer:
        if i.name == w:
            Wf = numpy_helper.to_array(i).astype(np.float64)
    for i in gq.initializer:
        if i.name == name:
            Wq = numpy_helper.to_array(i).astype(np.float64)
    if Wf is not None and Wq.shape == Wf.shape:
        m = np.abs(Wf) > 1e-12
        print(f"  Wq/Wf 中位数: {np.median(Wq[m]/Wf[m]):.4f}  corr: "
              f"{np.corrcoef(Wq.ravel(), Wf.ravel())[0,1]:.4f}")
    else:
        print(f"  形状: Wq {Wq.shape} vs Wf {None if Wf is None else Wf.shape}")
