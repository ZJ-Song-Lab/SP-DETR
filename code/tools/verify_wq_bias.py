# -*- coding: utf-8 -*-
"""验证 W_q / bias_q 编码正确性 (对照 fp32 图同名 initializer)。

编码假设(由反推确立):
  W_q  = round(W_fp32 * sw_mult) (+ offw?)      -> 线性回归 W_q = a*W + b
  bias_q = round(bias_fp32 * sa * sw_mult) - offa * colsum(W_q)   (激活带 offa)
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m8 = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
m0 = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
g8, g0 = m8.graph, m0.graph
inits8 = {i.name: i for i in g8.initializer}
inits0 = {i.name: i for i in g0.initializer}

producer = {}
for n in g8.node:
    for o in n.output:
        if o:
            producer[o] = n

# QMatmul 链收集 (含 Gemm)
chains = []
for n in g8.node:
    if n.op_type != "AscendDequant":
        continue
    prev = producer.get(n.input[0])
    if prev is None or prev.op_type not in ("Add", "MatMul", "Gemm", "Conv"):
        continue
    # 找到计算节点
    calc = prev
    add = prev if prev.op_type == "Add" else None
    if add is not None:
        mm = producer.get(add.input[0]) or producer.get(add.input[1])
    else:
        mm = prev
    if mm is None or mm.op_type not in ("MatMul", "Gemm", "Conv"):
        continue
    q = producer.get(mm.input[0])
    if q is None or q.op_type != "AscendQuant":
        continue
    wname = mm.input[1] if mm.input[1] in inits8 else mm.input[0]
    bname = None
    if add is not None:
        bname = add.input[1] if add.input[1] in inits8 else (
            add.input[0] if add.input[0] in inits8 else None)
    elif len(mm.input) > 2 and mm.input[2] in inits8:
        bname = mm.input[2]  # Gemm C / Conv B
    attrs = {}
    for a in q.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = a.f
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
    chains.append(dict(
        qname=(q.name or "?")[:60], sa=attrs.get("scale"),
        offa=attrs.get("offset", 0.0), W=wname, B=bname, op=mm.op_type,
        mmname=mm.name or "", addname=add.name if add is not None else ""))
print(f"链: {len(chains)} (MatMul/Gemm/Conv)")

# fp32 图按节点名配对: int8 图节点名保留原名, fp32 图同名节点的 input 即 fp32 权重
mm0 = {n.name: n for n in g0.node if n.name}
add0 = {n.name: n for n in g0.node if n.name and n.op_type == "Add"}
gemm0 = {n.name: n for n in g0.node if n.name and n.op_type == "Gemm"}
conv0 = {n.name: n for n in g0.node if n.name and n.op_type == "Conv"}

# 检验
w_stats, b_stats = [], []
bad_w, bad_b = [], []
for c in chains:
    # fp32 权重名: 同名节点 input[1]
    ref = mm0.get(c["mmname"]) or gemm0.get(c["mmname"]) or conv0.get(c["mmname"])
    w0name = ref.input[1] if (ref is not None and len(ref.input) > 1
                              and ref.input[1] in inits0) else None
    if w0name is None:
        continue
    Wq = numpy_helper.to_array(inits8[c["W"]]).astype(np.float64)
    W0 = numpy_helper.to_array(inits0[w0name]).astype(np.float64)
    if Wq.shape != W0.shape:
        print(f"  [shape mismatch] {c['W']}: {Wq.shape} vs {W0.shape}")
        continue
    # 线性回归 Wq = a*W0 + b
    m = W0 != 0
    if m.sum() < 10:
        continue
    A = np.stack([W0[m], np.ones(m.sum())], 1)
    coef, *_ = np.linalg.lstsq(A, Wq[m], rcond=None)
    a, b = coef
    resid = Wq[m] - (W0[m] * a + b)
    corr = np.corrcoef(W0[m], Wq[m])[0, 1]
    w_stats.append((c["qname"], a, b, np.abs(resid).max(), corr, c["sa"], c["offa"]))
    if corr < 0.99 or np.abs(resid).max() > 1.5:
        bad_w.append(c["qname"])

    # bias 检验: fp32 bias 名通过同名 Add/Gemm 节点配对
    b0name = None
    if c["addname"] and c["addname"] in add0:
        ra = add0[c["addname"]]
        for t in ra.input:
            if t in inits0:
                b0name = t
    elif c["op"] == "Gemm" and c["mmname"] in gemm0:
        rg = gemm0[c["mmname"]]
        if len(rg.input) > 2 and rg.input[2] in inits0:
            b0name = rg.input[2]
    if c["B"] and b0name:
        bq = numpy_helper.to_array(inits8[c["B"]]).astype(np.float64)
        b0 = numpy_helper.to_array(inits0[b0name]).astype(np.float64)
        if bq.shape == b0.shape and a > 0:
            expect = np.round(b0 * c["sa"] * a)
            if c["offa"] != 0.0:
                expect = expect - c["offa"] * Wq.sum(axis=0)
            err = np.abs(bq - expect)
            rel = err / (np.abs(expect) + 1e-9)
            b_stats.append((c["qname"], err.max(), np.median(rel), c["offa"]))
            if np.median(rel) > 0.2:
                bad_b.append((c["qname"], np.median(rel), c["offa"]))

print(f"\n权重回归: {len(w_stats)} 条, corr<0.99 或残差>1.5 的: {len(bad_w)}")
print("\n样本 (qname, sw_mult, offw, max|resid|, corr, sa, offa):")
for s in w_stats[:6] + [s for s in w_stats if s[6] != 0.0][:6]:
    print(f"  {s[0][:58]:60s} a={s[1]:9.3f} b={s[2]:8.3f} resid={s[3]:6.2f} "
          f"corr={s[4]:.4f} sa={s[5]:.4g} offa={s[6]}")
corrs = [s[4] for s in w_stats]
resids = [s[3] for s in w_stats]
print(f"  corr: min={min(corrs):.4f} median={np.median(corrs):.4f}")
print(f"  resid: median={np.median(resids):.3f} p95={np.percentile(resids,95):.3f} max={max(resids):.2f}")

print(f"\nbias 检验: {len(b_stats)} 条, 相对误差>20% 的: {len(bad_b)}")
for qn, rel, offa in bad_b[:10]:
    print(f"  {qn[:58]:60s} median_rel={rel:.3f} offa={offa}")
rels = [s[1] for s in b_stats]
if rels:
    print(f"  bias max|err|: median={np.median(rels):.3g} max={max(rels):.3g}")

# quant83 (offset=-128 反号嫌疑) 详情
print("\n=== quant83 详情 ===")
for c in chains:
    if "quant83" not in c["qname"] and "quant83" not in c["mmname"] \
            and "quant83" not in c["W"]:
        continue
    print(f"  {c['qname']}  sa={c['sa']} offa={c['offa']} op={c['op']}")
    ref = mm0.get(c["mmname"]) or gemm0.get(c["mmname"]) or conv0.get(c["mmname"])
    w0name = ref.input[1] if (ref is not None and len(ref.input) > 1
                              and ref.input[1] in inits0) else None
    a = b = None
    if w0name is not None:
        Wq = numpy_helper.to_array(inits8[c["W"]]).astype(np.float64)
        W0 = numpy_helper.to_array(inits0[w0name]).astype(np.float64)
        m = W0 != 0
        a, b = np.linalg.lstsq(
            np.stack([W0[m], np.ones(m.sum())], 1), Wq[m], rcond=None)[0]
        print(f"    W_q vs W_fp32: a={a:.4f} b={b:.4f} "
              f"corr={np.corrcoef(W0[m], Wq[m])[0,1]:.4f}")
        print(f"    W_q[min,max]=[{Wq.min()},{Wq.max()}] "
              f"W_fp32[min,max]=[{W0.min():.4f},{W0.max():.4f}]")
    b0name = None
    if c["addname"] and c["addname"] in add0:
        for t in add0[c["addname"]].input:
            if t in inits0:
                b0name = t
    if c["B"] and b0name and a is not None:
        bq = numpy_helper.to_array(inits8[c["B"]]).astype(np.float64)
        b0 = numpy_helper.to_array(inits0[b0name]).astype(np.float64)
        print(f"    bias_q[:5]={bq[:5]}")
        print(f"    bias_fp[:5]={b0[:5]}")
        expect = np.round(b0 * c["sa"] * a) - c["offa"] * Wq.sum(axis=0)
        print(f"    expect[:5] ={expect[:5]}")
