# -*- coding: utf-8 -*-
"""诊断 self_attn/MatMul_4 链 (offa=-128, 拟合出负 scale)。"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
TARGET = "/transformer/decoder/layers.0/self_attn/MatMul_4"

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

# int8 图: 找到目标链全部节点
for n in gq.node:
    if n.name != TARGET:
        continue
    print("== int8 节点:", n.op_type)
    print("   inputs:", list(n.input))
    print("   output:", list(n.output))
    dq = None
    for cand in gq.node:
        if cand.op_type == "AscendDequant" and cand.input[0] == n.output[0]:
            dq = cand
    add = qprod.get(n.output[0])
    print("   下游:", add.op_type if add else None, "->",
          dq.op_type if dq else None)
    qn = qprod.get(n.input[0])
    print("   上游 Quant:", qn.name if qn else None)
    if qn is not None:
        for a in qn.attribute:
            print(f"      {a.name} = {a.f if a.type==onnx.AttributeProto.FLOAT else a.i}")
        print("      Quant 输入(fp 名):", qn.input[0])
    if dq is not None:
        S = qinit[dq.input[1]]
        print("   Dequant 输出名:", dq.output[0], " S =", np.ravel(S)[:3])

# fp32 图同名节点
mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp = mfp.graph
for n in gfp.node:
    if n.name == TARGET:
        print("\n== fp32 节点:", n.op_type)
        print("   inputs:", list(n.input))
        print("   output:", list(n.output))
        xf = n.input[0]
        yf = n.output[0]
        break

fp_names = {o for nn in gfp.node for o in nn.output if o}
need = {t for t in (xf,) if t in fp_names}
# y 用 Dequant 输出名映射
yname = dq.output[0]
for cand in (yname, yname + "_output_0", yname.replace("_output_0", "")):
    if cand in fp_names:
        need.add(cand)
        yname = cand
        break
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in need:
        del gfp.value_info[i]
for nm_ in need:
    gfp.output.append(helper.make_tensor_value_info(nm_, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = s.run(None, {s.get_inputs()[0].name: x0})
val = {o.name: arr for o, arr in zip(s.get_outputs(), outs)}

X = np.asarray(val[xf], dtype=np.float64)
Y = np.asarray(val[yname], dtype=np.float64)
print(f"\nX {xf[:60]} shape={X.shape} range=[{X.min():.4f},{X.max():.4f}]")
print(f"Y {yname[:60]} shape={Y.shape} range=[{Y.min():.4f},{Y.max():.4f}]")

# 重算 acc
sa, offa = 15.6084, -128.0  # 从上面打印确认
# (占位, 用属性里的真实值重取)
for a in qn.attribute:
    if a.name == "scale":
        sa = a.f
    if a.name == "offset":
        offa = a.f
q = np.clip(np.round(X * sa) + offa, -128, 127)
Wq = qinit[n.input[1]].astype(np.float64)
print(f"sa={sa} offa={offa} Wq {Wq.shape} X {X.shape}")
# int8 MatMul: q 的最后两维 @ Wq
acc = (q.reshape(-1, q.shape[-1]) @ Wq).reshape(q.shape[:-1] + Wq.shape[1:])
# bias
bias = qinit.get(add.input[1]) if add.op_type == "Add" else None
if bias is None and add.op_type == "Add":
    bias = qinit.get(add.input[0])
print("bias:", None if bias is None else (bias.dtype, bias.shape,
      float(bias.min()), float(bias.max())))
if bias is not None:
    acc = acc + bias.astype(np.float64)
print(f"acc shape={acc.shape} range=[{acc.min():.1f},{acc.max():.1f}]")
print(f"Y   shape={Y.shape} range=[{Y.min():.4f},{Y.max():.4f}]")
if Y.size == acc.size:
    c = np.corrcoef(Y.ravel(), acc.ravel())[0, 1]
    print(f"corr(Y, acc) = {c:.4f}")
    # 试: Y vs acc 不带 bias
    acc2 = (q.reshape(-1, q.shape[-1]) @ Wq).reshape(q.shape[:-1] + Wq.shape[1:])
    c2 = np.corrcoef(Y.ravel(), acc2.ravel())[0, 1]
    print(f"corr(Y, acc_nobias) = {c2:.4f}")
