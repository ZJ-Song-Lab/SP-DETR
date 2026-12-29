# -*- coding: utf-8 -*-
"""忠实 int8 图仿真(逐链独立): 用图内真实 W_q/bias_q/sa/offa 计算 acc,
与 fp32 真值 Y 拟合有效 scale, 检验 Dequant 的 S 是否自洽 (S/scale_fit 是否 2^k 常数)。

若某链 S 编码错误, ATC 按错误 S 反量化 -> 输出错, 且修 bias 无法挽救。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
_ap = argparse.ArgumentParser()
_ap.add_argument("--src", default="rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx")
_ap.add_argument("--meta", default="tap_meta.json")
_ap.add_argument("--out", default="faithful_acc_000011.npz")
_a = _ap.parse_args()

SRC = RUNS / _a.src
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
TAPS = RUNS / _a.meta

mq = onnx.load(str(SRC))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

# fp32 图: 取 X/Y 真值 (量化节点的输入 & Dequant 输出名)
mfp = onnx.load(str(FP32))
gfp = mfp.graph
fp_names = {o for n in gfp.node for o in n.output if o}
fp_node = {n.name: n for n in gfp.node if n.name}


def fp_name(nm_):
    for cand in (nm_, nm_ + "_output_0", nm_.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


# 需要的 fp32 张量: 每条链的 Quant 输入 X 与 Dequant 输出 Y
chains = []  # dict(calc, qname, sa, offa, xtap, ytap, S, Wq, bq, dtype)
for n in gq.node:
    if n.op_type != "AscendDequant":
        continue
    prev = qprod.get(n.input[0])
    calc = None
    if prev is not None and prev.op_type == "Add":
        calc = qprod.get(prev.input[0]) or qprod.get(prev.input[1])
        bias = qinit.get(prev.input[1])
        if bias is None:
            bias = qinit.get(prev.input[0])
    elif prev is not None:
        calc, bias = prev, None
    if calc is None:
        continue
    q = qprod.get(calc.input[0])
    if q is None or q.op_type != "AscendQuant":
        continue
    sa, offa = None, 0.0
    for a in q.attribute:
        if a.name == "scale" and a.type == onnx.AttributeProto.FLOAT:
            sa = a.f
        elif a.name == "offset" and a.type == onnx.AttributeProto.FLOAT:
            offa = a.f
    if sa is None:
        continue
    # fp32 图同名节点 -> X 输入名 & Y 输出名
    n_fp = fp_node.get(calc.name)
    if n_fp is None:
        continue
    xt = fp_name(n_fp.input[0])
    yt = fp_name(n.output[0])
    if xt is None or yt is None:
        continue
    Wq = qinit.get(calc.input[1])
    if Wq is None:
        continue
    # Gemm: input[2] 是 bias; Dequant S
    S = qinit.get(n.input[1]) if n.input[1] in qinit else None
    chains.append(dict(name=calc.name, op=calc.op_type, sa=sa, offa=offa,
                       xt=xt, yt=yt, tap=n.output[0], S=S, Wq=Wq, bq=bias))
print(f"可仿真链: {len(chains)}")

# fp32 前向取真值
need = set()
for c in chains:
    need.add(c["xt"])
    need.add(c["yt"])
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in need:
        del gfp.value_info[i]
for nm_ in need:
    if nm_ in fp_names:
        gfp.output.append(helper.make_tensor_value_info(nm_, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = s.run(None, {s.get_inputs()[0].name: x0})
val = {o.name: arr for o, arr in zip(s.get_outputs(), outs)}
print(f"fp32 前向取得 {len(val)} 张量")

# ---- 逐链仿真 ----
rows = []
accs = {}  # tap 名 -> 本地仿真 acc (int32 累加器真值, 供板上 tap 三方对比)
for c in chains:
    X = np.asarray(val[c["xt"]], dtype=np.float64)
    Y = np.asarray(val[c["yt"]], dtype=np.float64)
    q = np.clip(np.round(X * c["sa"]) + c["offa"], -128, 127)
    Wq = c["Wq"].astype(np.float64)
    op = c["op"]
    if op == "MatMul":
        acc = q @ Wq
        if c["bq"] is not None:
            acc = acc + c["bq"].astype(np.float64)
    elif op == "Gemm":
        # int8 图 Gemm: transB=0 且 W_q 已预转置 (K,N)
        acc = q @ Wq
        bq = c["bq"]
        if bq is not None:
            acc = acc + bq.astype(np.float64)
    elif op == "Conv":
        # 手动 conv2d (N,I,H,W), Wq (O,I,kh,kw), 无 bias
        qf = q[0]  # (I,H,W)
        O, I, kh, kw = Wq.shape
        pad = 0
        H, W_ = qf.shape[1], qf.shape[2]
        if kh == 1 and qf.shape[1] == Y.shape[2]:  # 1x1
            acc = np.einsum("ihw,oi->ohw", qf, Wq[:, :, 0, 0])
            acc = acc[None]
        else:
            ho = H - kh + 1
            wo = W_ - kw + 1
            cols = np.zeros((I * kh * kw, ho * wo))
            idx = 0
            for i in range(I):
                for ky in range(kh):
                    for kx in range(kw):
                        cols[idx] = qf[i, ky:ky + ho, kx:kx + wo].ravel()
                        idx += 1
            acc = (Wq.reshape(O, -1).astype(np.float64) @ cols).reshape(O, ho, wo)[None]
    else:
        continue
    # Y 与 acc 对齐
    Yf = Y.ravel()
    Af = acc.ravel()
    if Yf.size != Af.size:
        rows.append((c, None, f"SIZE y={Yf.size} a={Af.size}"))
        continue
    # 最小二乘拟合有效 scale (含截距检测)
    denom = float((Af * Af).sum())
    if denom < 1e-9:
        rows.append((c, None, "ZERO_ACC"))
        continue
    scale_fit = float((Yf * Af).sum() / denom)
    resid = Yf - scale_fit * Af
    rel = float(np.abs(resid).mean() / (np.abs(Yf).mean() + 1e-9))
    S = c["S"]
    Sv = float(np.ravel(S)[0]) if S is not None else float("nan")
    k_log2 = float(np.log2(Sv / scale_fit)) if (S is not None and scale_fit > 0
                                                and np.isfinite(Sv) and Sv > 0) else float("nan")
    rows.append((c, (scale_fit, Sv, k_log2, rel), "OK"))
    accs[c["tap"]] = acc.astype(np.float32)

ok = [r for r in rows if r[2] == "OK"]
print(f"\n{'op':<7} {'offa':>5} {'scale_fit':>12} {'S':>14} {'log2(S/fit)':>12} {'resid_rel':>10}  name")
ks = []
for c, v, st in rows:
    if st != "OK":
        print(f"{c['op']:<7} {c['offa']:>5.1f}  --- {st} --- {c['name'][:60]}")
        continue
    scale_fit, Sv, k_log2, rel = v
    print(f"{c['op']:<7} {c['offa']:>5.1f} {scale_fit:>12.6g} {Sv:>14.6g} {k_log2:>12.4f} {rel:>10.5f}  {c['name'][:60]}")
    if np.isfinite(k_log2):
        ks.append(k_log2)
np.savez(RUNS / _a.out, **accs)
print(f"saved {_a.out} ({len(accs)} arrays)")
if ks:
    print(f"\nlog2(S/scale_fit): min={min(ks):.3f} max={max(ks):.3f} "
          f"mean={np.mean(ks):.3f} std={np.std(ks):.3f} n={len(ks)}")
    print("若 std 大(>0.5): S 编码链间不一致 -> modelslim 的 S 有 bug")
    print("若 mean 非常数但 std 小: ATC 用固定公式 acc*S/2^k, k 非 2 的幂需另解")
