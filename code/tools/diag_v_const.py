# -*- coding: utf-8 -*-
"""验证 MatMul_4 固化 V 常量的正确性: int8 initializer vs fp32 前向真值。"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"))
gq = mq.graph
WNAME = "/transformer/decoder/layers.0/self_attn/Reshape_5_output_0_88"
Wq = None
for i in gq.initializer:
    if i.name == WNAME:
        Wq = numpy_helper.to_array(i).astype(np.float64)
print(f"固化 V: dtype int8, shape {Wq.shape}, range [{Wq.min()},{Wq.max()}]")

# 找量化 V 的 Quant 节点 (生产 Reshape_5_output_0_quant_88?) 与 attn 侧 quant
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n
mm4 = None
for n in gq.node:
    if n.name == "/transformer/decoder/layers.0/self_attn/MatMul_4":
        mm4 = n
        break
# V 侧: input[1] 是 initializer; 检查是否有量化 V 的 Quant(应该没有, 固化了)
# attn 侧 Quant:
attn_q = qprod[mm4.input[0]]
print("attn 侧 Quant:", attn_q.name)
for a in attn_q.attribute:
    print(f"   {a.name} = {a.f if a.type == onnx.AttributeProto.FLOAT else a.i}")

# fp32 图前向: 取 Reshape_5_output_0 (V 真值) 和 Softmax_output_0 (attn 真值)
mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp = mfp.graph
VT = "/transformer/decoder/layers.0/self_attn/Reshape_5_output_0"
AT = "/transformer/decoder/layers.0/self_attn/Softmax_output_0"
MT = "/transformer/decoder/layers.0/self_attn/MatMul_4_output_0"
for nm_ in (VT, AT, MT):
    for i in range(len(gfp.value_info) - 1, -1, -1):
        if gfp.value_info[i].name == nm_:
            del gfp.value_info[i]
    gfp.output.append(helper.make_tensor_value_info(nm_, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = s.run(None, {s.get_inputs()[0].name: x0})
val = {o.name: arr for o, arr in zip(s.get_outputs(), outs)}
V = np.asarray(val[VT], dtype=np.float64)
A = np.asarray(val[AT], dtype=np.float64)
Y = np.asarray(val[MT], dtype=np.float64)  # fp 图真实输出
print(f"\nV 真值: {V.shape} range [{V.min():.4f},{V.max():.4f}]")
print(f"attn 真值: {A.shape} range [{A.min():.4f},{A.max():.4f}]")
print(f"Y_fp(MatMul_4_output_0): {Y.shape} range [{Y.min():.4f},{Y.max():.4f}]")
print(f"corr(Y_fp, A@V) = {np.corrcoef(Y.ravel(), (A @ V).ravel())[0, 1]:.6f}")

# Wq 与 V 的关系
if Wq.shape == V.shape:
    c = np.corrcoef(Wq.ravel(), V.ravel())[0, 1]
    m = np.abs(V) > 1e-9
    sw = np.median(Wq[m] / V[m]) if m.any() else float("nan")
    print(f"corr(Wq, V_true) = {c:.4f}  Wq/V 中位 = {sw:.4f}")
    Vhat = Wq / sw if np.isfinite(sw) and sw != 0 else Wq
    print(f"反量化误差: mean|Vhat-V|/mean|V| = "
          f"{np.abs(Vhat - V).mean() / np.abs(V).mean():.4f}")
else:
    print("形状不匹配:", Wq.shape, V.shape)

# 完整链数值验证: acc = quant(A) @ Wq, 对照 fp 图真实输出
sa = 183.86439514160156
offa = -128.0
qa = np.clip(np.round(A * sa) + offa, -128, 127)
acc = qa @ Wq
print(f"\nacc: range [{acc.min():.1f},{acc.max():.1f}]")
print(f"Y  : range [{Y.min():.3f},{Y.max():.3f}]")
c2 = np.corrcoef(Y.ravel(), acc.ravel())[0, 1]
print(f"corr(Y, acc) = {c2:.4f}")
sc = (Y.ravel() * acc.ravel()).sum() / (acc.ravel() ** 2).sum()
print(f"最小二乘 scale = {sc:.6g}   1/sa = {1/sa:.6g}")

# ---- 消融: 逐步去掉组件, 定位负相关来源 ----
print("\n===== 消融 =====")
Vh = Wq / 6.81  # 反量化 V


def cc(a, b):
    return float(np.corrcoef(np.asarray(a).ravel(), np.asarray(b).ravel())[0, 1])


print(f"[1] corr(Y_fp, A@V_true)          = {cc(Y, A @ V):+.4f}   (基准=+1?)")
print(f"[2] corr(Y_fp, A@Vhat)            = {cc(Y, A @ Vh):+.4f}")
print(f"[3] corr(Y_fp, qa@Wq)             = {cc(Y, qa @ Wq):+.4f}   (含 offa)")
q_nooff = np.round(A * sa)
print(f"[4] corr(Y_fp, round(A*sa)@Wq)    = {cc(Y, q_nooff @ Wq):+.4f}   (无 offa)")
q_sym = np.clip(np.round(A * sa), -128, 127)
print(f"[5] corr(Y_fp, clip(round)@Wq)    = {cc(Y, q_sym @ Wq):+.4f}   (对称clip)")
print(f"[6] corr(Y_fp, A@Wq)              = {cc(Y, A @ Wq):+.4f}   (A不量化)")

# 头/通道分解: 哪些 head 的 corr 是负的?
for h in range(8):
    ch = cc(Y[0, h], acc[0, h])
    print(f"    head {h}: corr = {ch:+.4f}  Yabs={np.abs(Y[0,h]).mean():.2f} "
          f"accabs={np.abs(acc[0,h]).mean():.0f}")
# per-channel slope (对 head 0): 每个 c 拟合 acc[:,c] vs Y[:,c]
print("    head0 per-channel 最小二乘斜率(前8个 c):")
h = 0
for c in range(8):
    yv = Y[0, h, :, c]
    av = acc[0, h, :, c]
    sl = (yv * av).sum() / (av * av).sum()
    print(f"      c={c}: slope={sl:.3e}")

