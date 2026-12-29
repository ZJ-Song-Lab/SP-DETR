# -*- coding: utf-8 -*-
"""修复 modelslim PTQ 导出图的两个编码 bug, 产出 int8ms-fixed.onnx。

bug1 (核心): 非对称激活量化 (offa != 0) 链的 bias_q 漏掉修正项。
    正确: bias_q = round(b_fp32 * sa * sw) - offa * colsum(W_q)
    实际: bias_q = round(b_fp32 * sa * sw)          <- 漏 -offa*colsum(W_q)
    修复: bias_q -= offa * colsum(W_q)   (W_q 沿 K 维求和, 整数精确)

bug2: int8 Gemm 的 alpha=0, beta=0 (fp32 原版默认 1,1) -> 标准语义下输出恒 0。
    修复: alpha=1, beta=1。

验证: 修复后对抽样链重算 Y/acc 比值, 应转为正值。
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
g = m.graph
inits = {i.name: i for i in g.initializer}

producer = {}
for n in g.node:
    for o in n.output:
        if o:
            producer[o] = n

# ---- 修复 1: bias_q ----
fixed = []
for n in g.node:
    if n.op_type != "AscendDequant":
        continue
    prev = producer.get(n.input[0])
    if prev is None or prev.op_type != "Add":
        continue
    mm = producer.get(prev.input[0]) or producer.get(prev.input[1])
    if mm is None or mm.op_type != "MatMul":
        continue
    q = producer.get(mm.input[0])
    if q is None or q.op_type != "AscendQuant":
        continue
    attrs = {}
    for a in q.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = a.f
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
    offa = attrs.get("offset", 0.0)
    if offa == 0.0:
        continue
    wname = mm.input[1] if mm.input[1] in inits else mm.input[0]
    bname = prev.input[1] if prev.input[1] in inits else prev.input[0]
    if wname not in inits or bname not in inits:
        continue
    Wq = numpy_helper.to_array(inits[wname])
    bq = numpy_helper.to_array(inits[bname])
    if Wq.ndim != 2 or bq.shape != (Wq.shape[1],):
        print(f"  [skip] 形状异常 {bname} {bq.shape} vs W {Wq.shape}")
        continue
    corr = (-offa * Wq.sum(axis=0)).astype(bq.dtype)
    bq_new = bq + corr
    # 替换 initializer
    for i, it in enumerate(g.initializer):
        if it.name == bname:
            g.initializer[i].CopyFrom(numpy_helper.from_array(bq_new, bname))
            break
    fixed.append((q.name or "?", offa, int(np.abs(corr).max()),
                  int(np.abs(bq).max()), int(np.abs(bq_new).max())))
print(f"bug1 修复: {len(fixed)} 条 bias_q (offa, |corr|max, |bq_old|max, |bq_new|max):")
for name, offa, cm, bo, bn in fixed:
    print(f"  {name[:58]:60s} offa={offa:6.1f} corr_max={cm:7d} "
          f"bq {bo:7d} -> {bn:7d}")

# ---- 修复 2: Gemm alpha/beta ----
gfixed = 0
for n in g.node:
    if n.op_type != "Gemm":
        continue
    for a in n.attribute:
        if a.name in ("alpha", "beta") and a.f == 0.0:
            a.f = 1.0
            gfixed += 1
print(f"bug2 修复: Gemm alpha/beta 置 1 共 {gfixed} 处")

OUT = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed.onnx"
onnx.save(m, str(OUT))
print(f"saved {OUT.name}")

# ---- 数值复验: 抽样链 Y/acc 应转正 ----
m0 = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
g0 = m0.graph
fp_names = {o for n in g0.node for o in n.output if o}


def fp_name(nm):
    for cand in (nm, nm + "_output_0", nm.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


# 重载修复后的图
m2 = onnx.load(str(OUT))
g2 = m2.graph
inits2 = {i.name: i for i in g2.initializer}
producer2 = {}
for n in g2.node:
    for o in n.output:
        if o:
            producer2[o] = n

chains = []
for n in g2.node:
    if n.op_type != "AscendDequant":
        continue
    prev = producer2.get(n.input[0])
    if prev is None or prev.op_type not in ("Add", "Gemm"):
        continue
    add = prev if prev.op_type == "Add" else None
    mm = producer2.get(add.input[0]) if add else prev
    if add is not None:
        mm = producer2.get(add.input[0]) or producer2.get(add.input[1])
    if mm is None or mm.op_type not in ("MatMul", "Gemm"):
        continue
    q = producer2.get(mm.input[0])
    if q is None or q.op_type != "AscendQuant":
        continue
    attrs = {}
    for a in q.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = a.f
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
    wname = mm.input[1] if mm.input[1] in inits2 else mm.input[0]
    bname = None
    if add is not None:
        bname = add.input[1] if add.input[1] in inits2 else (
            add.input[0] if add.input[0] in inits2 else None)
    elif len(mm.input) > 2 and mm.input[2] in inits2:
        bname = mm.input[2]
    chains.append(dict(qname=q.name or "?", sa=attrs.get("scale"),
                       offa=attrs.get("offset", 0.0), X=q.input[0], Y=n.output[0],
                       Wq=numpy_helper.to_array(inits2[wname]).astype(np.float64),
                       Bq=numpy_helper.to_array(inits2[bname]).astype(np.float64)
                       if bname else None, op=mm.op_type))

# 选非对称样本
picked = [c for c in chains if c["offa"] != 0.0][:6]
need = set()
for c in picked:
    for nm in (c["X"], c["Y"]):
        fn = fp_name(nm)
        if fn:
            need.add(fn)
for i in range(len(g0.value_info) - 1, -1, -1):
    if g0.value_info[i].name in need:
        del g0.value_info[i]
for nm in need:
    g0.output.append(helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s0 = ort.InferenceSession(m0.SerializeToString(), so, providers=["CPUExecutionProvider"])
x = np.load(RUNS / "dump_input_000011.npy")
outs = s0.run(None, {s0.get_inputs()[0].name: x})
val = {o.name: arr for o, arr in zip(s0.get_outputs(), outs)}

print("\n复验 (修复后 Y/acc 应为正, quant83 原为负):")
for c in picked:
    fnX, fnY = fp_name(c["X"]), fp_name(c["Y"])
    if fnX is None or fnY is None:
        print(f"  skip {c['qname'][:50]}")
        continue
    X = val[fnX].astype(np.float64)
    Y = val[fnY].astype(np.float64)
    q = np.clip(np.round(X * c["sa"]) + c["offa"], -128, 127)
    acc = np.matmul(q, c["Wq"])
    if c["Bq"] is not None:
        acc = acc + c["Bq"]
    mask = np.abs(acc) > 10
    if mask.sum() < 10:
        mask = np.abs(acc) > 1
    ratio = np.median(Y[mask] / acc[mask]) if mask.sum() else float("nan")
    print(f"  {c['qname'].split('/')[-1][:50]:52s} offa={c['offa']:6.1f} "
          f"ratio={ratio:.6g} ({'正' if ratio > 0 else '负!'})")
