# -*- coding: utf-8 -*-
"""反推 AscendQuant/AscendDequant 真实语义。

方法: 对若干 (Quant -> MatMul(int8) -> Add(int32 bias) -> Dequant) 链:
  1. fp32 图前向取 Quant 输入 X 与 Dequant 输出 Y 的真实值
  2. 假设 q = Clip(Round(X*s)+off, -128,127), acc = q @ W_q + bias_q
  3. ratio = Y/acc 的中位数 = Dequant 有效 scale
  4. 对比 deq_scale 属性 S 与 ratio -> S/ratio 是否 2 的整数幂
     (判别 scale 语义是乘法系数还是除法系数)
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m8 = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
m0 = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
g8, g0 = m8.graph, m0.graph
inits8 = {i.name: i for i in g8.initializer}

producer, consumers = {}, {}
for n in g8.node:
    for o in n.output:
        if o:
            producer[o] = n
for n in g8.node:
    for i in n.input:
        if i:
            consumers.setdefault(i, []).append(n)

# 收集 QMatmul 链
chains = []
for n in g8.node:
    if n.op_type != "AscendDequant":
        continue
    add = producer.get(n.input[0])
    if add is None or add.op_type != "Add":
        continue
    mm = producer.get(add.input[0]) or producer.get(add.input[1])
    if mm is None or mm.op_type != "MatMul":
        continue
    q = producer.get(mm.input[0])
    if q is None or q.op_type != "AscendQuant":
        continue
    wname = mm.input[1] if mm.input[1] in inits8 else mm.input[0]
    bname = add.input[1] if add.input[1] in inits8 else add.input[0]
    attrs = {}
    for a in q.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = a.f
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
    S = float(np.ravel(numpy_helper.to_array(inits8[n.input[1]]))[0])
    chains.append(dict(
        qname=q.name or q.output[0], sa=attrs.get("scale"),
        offa=attrs.get("offset", 0.0), X=q.input[0], Y=n.output[0],
        Wq=numpy_helper.to_array(inits8[wname]).astype(np.float64),
        bq=numpy_helper.to_array(inits8[bname]).astype(np.float64)
        if bname in inits8 else None, S=S, mmname=mm.name))
print(f"QMatmul 链: {len(chains)}")

# 选样本: 前几个 + offset=-128 + offset=-1 + decoder + scale 最大
picked = {}
for c in chains:
    key = None
    if c["offa"] == -128.0:
        key = "off-128"
    elif c["offa"] == -1.0:
        key = "off-1"
    picked.setdefault(key or f"sym", c)
    if c is chains[0]:
        picked["first"] = c
picked = list(picked.values())[:6]

# fp32 图前向取 X/Y: 名字可能丢 _output_0 后缀，双向试
fp_names = {o for n in g0.node for o in n.output if o} | set(inits8)
fp_inits = {i.name: i for i in g0.initializer}


def fp_name(nm):
    for cand in (nm, nm + "_output_0", nm.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


x = np.load(RUNS / "dump_input_000011.npy")
need = set()
for c in picked:
    for nm in (c["X"], c["Y"]):
        fn = fp_name(nm)
        if fn:
            need.add(fn)
        else:
            print(f"  [warn] fp32 图找不到 {nm}")
# 移除 value_info 中同名条目避免冲突，然后加输出
for i in range(len(g0.value_info) - 1, -1, -1):
    if g0.value_info[i].name in need:
        del g0.value_info[i]
for nm in need:
    g0.output.append(helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s0 = ort.InferenceSession(m0.SerializeToString(), so, providers=["CPUExecutionProvider"])
outs = s0.run(None, {s0.get_inputs()[0].name: x})
val = {o.name: arr for o, arr in zip(s0.get_outputs(), outs)}
print(f"fp32 前向完成, 取回 {len(need)} 个张量")

print("\n反推 (假设 quant=q=clip(round(X*s)+off), deq 有效 scale=median(Y/acc)):")
for c in picked:
    fnX, fnY = fp_name(c["X"]), fp_name(c["Y"])
    if fnX is None or fnY is None:
        print(f"  skip {c['qname']}")
        continue
    X = val[fnX].astype(np.float64)
    Y = val[fnY].astype(np.float64)
    sa, offa = c["sa"], c["offa"]
    q = np.clip(np.round(X * sa) + offa, -128, 127)
    acc = np.matmul(q, c["Wq"])
    if c["bq"] is not None:
        acc = acc + c["bq"]
    mask = np.abs(acc) > 10
    if mask.sum() < 10:
        mask = np.abs(acc) > 1
    ratio = np.median(Y[mask] / acc[mask])
    S = c["S"]
    k = np.log2(S / ratio) if ratio > 0 else float("nan")
    print(f"  {c['qname'].split('/')[-1][:52]:54s}")
    print(f"    sa={sa:.4g} off={offa}  X_range=[{X.min():.3g},{X.max():.3g}]"
          f"  Y_range=[{Y.min():.3g},{Y.max():.3g}]")
    print(f"    acc_range=[{acc.min():.3g},{acc.max():.3g}]  deq有效scale={ratio:.6g}"
          f"  S={S:.6g}  S/ratio={S/ratio:.6g} (log2={k:.3f})")

# 对照: 除法假设 q=clip(round(X/s)+off)
print("\n对照除法假设 q=clip(round(X/s)+off):")
for c in picked:
    fnX, fnY = fp_name(c["X"]), fp_name(c["Y"])
    if fnX is None or fnY is None:
        continue
    X = val[fnX].astype(np.float64)
    Y = val[fnY].astype(np.float64)
    sa, offa = c["sa"], c["offa"]
    q = np.clip(np.round(X / sa) + offa, -128, 127)
    acc = np.matmul(q, c["Wq"])
    if c["bq"] is not None:
        acc = acc + c["bq"]
    mask = np.abs(acc) > 10
    if mask.sum() < 10:
        mask = np.abs(acc) > 1
    ratio = np.median(Y[mask] / acc[mask]) if mask.sum() else float("nan")
    S = c["S"]
    k = np.log2(S / ratio) if ratio and ratio > 0 else float("nan")
    print(f"    {c['qname'].split('/')[-1][:50]:52s} ratio={ratio:.6g}"
          f"  S/ratio={S/ratio:.6g} (log2={k:.3f})")
