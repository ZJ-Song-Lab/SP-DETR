# -*- coding: utf-8 -*-
"""诊断 int8ms 的 AscendQuant/Dequant 接线语义。

关键问题:
  Q1. AscendQuant 的 offset 分布（对称 or 非对称）
  Q2. AscendQuant 输出的消费者是谁（直接 Dequant? MatMul? 其他算子?）
  Q3. AscendDequant 输入的生产者是谁，其 scale initializer 与配对 Quant 的 scale 关系
  Q4. MatMul 权重 dtype（fp32 or int8）→ Dequant scale 是否融合了权重 scale
"""
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
g = m.graph
inits = {i.name: i for i in g.initializer}

# 生产者/消费者映射
producer = {}
consumers = defaultdict(list)
for n in g.node:
    for o in n.output:
        if o:
            producer[o] = n
    for i in n.input:
        if i:
            consumers[i].append(n)

# ---- Q1: offset 分布 ----
quants = [n for n in g.node if n.op_type == "AscendQuant"]
dequants = [n for n in g.node if n.op_type == "AscendDequant"]
print(f"AscendQuant={len(quants)} AscendDequant={len(dequants)}")

off_dist = Counter()
qinfo = {}  # output -> (scale, offset, qb)
for n in quants:
    attrs = {}
    for a in n.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = a.f
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
        elif a.type == onnx.AttributeProto.FLOATS:
            attrs[a.name] = list(a.floats)
    sc, off, qb = attrs.get("scale"), attrs.get("offset", 0.0), attrs.get("quant_bit", 8)
    if isinstance(sc, list):
        sc = sc[0] if len(sc) == 1 else sc
    if isinstance(off, list):
        off = off[0] if len(off) == 1 else off
    off_dist[(qb, off)] += 1
    qinfo[n.output[0]] = (sc, off, qb)
print(f"offset 分布 (quant_bit, offset) -> count: {dict(off_dist)}")

nz = [(n.name or n.output[0], qinfo[n.output[0]]) for n in quants
      if qinfo[n.output[0]][1] != 0.0]
print(f"offset != 0 的节点 ({len(nz)}):")
for name, (sc, off, qb) in nz[:20]:
    print(f"    {name}  scale={sc} offset={off} qb={qb}")

# scale 数值分布（top10 最大）
scales = sorted([qinfo[n.output[0]][0] for n in quants if isinstance(qinfo[n.output[0]][0], float)],
                reverse=True)
print(f"Quant scale top10: {[f'{s:.4g}' for s in scales[:10]]}")
print(f"Quant scale min:   {scales[-1]:.4g}")

# ---- Q2: AscendQuant 输出的消费者 op 类型 ----
qc = Counter()
qout_examples = defaultdict(list)
for n in quants:
    for c in consumers.get(n.output[0], []):
        qc[c.op_type] += 1
        qout_examples[c.op_type].append(n.output[0].split("/")[-1])
print(f"\nAscendQuant 输出被谁消费: {dict(qc)}")
for t, ex in qout_examples.items():
    print(f"    {t}: {ex[:3]}")

# ---- Q3: AscendDequant 输入的生产者 op 类型 + scale 配对 ----
dp = Counter()
pair_ratio = []  # (dequant scale / 配对 quant scale)
unpaired = []
for n in dequants:
    x, sname = n.input[0], n.input[1]
    p = producer.get(x)
    dp[p.op_type if p else "INPUT/INIT"] += 1
    dsc = numpy_helper.to_array(inits[sname]) if sname in inits else None
    dsc = float(np.ravel(dsc)[0]) if dsc is not None and np.size(dsc) == 1 else dsc
    if p is not None and p.op_type == "AscendQuant":
        qsc, off, qb = qinfo[p.output[0]]
        if isinstance(qsc, float) and isinstance(dsc, float):
            pair_ratio.append((n.name or "", dsc, qsc, dsc / qsc if qsc else float("inf")))
    else:
        unpaired.append((x.split("/")[-1], p.op_type if p else None, dsc))
print(f"\nAscendDequant 输入的生产者: {dict(dp)}")
print(f"Quant->...->Dequant 直连配对数: {len(pair_ratio)}")
ratios = Counter(f"{r / qsc:.6g}" for _, dsc, qsc, r in pair_ratio)
print(f"deq_scale / quant_scale 比值分布: {dict(ratios)}")
for name, dsc, qsc, r in pair_ratio[:10]:
    print(f"    {name}  deq={dsc:.6g} quant={qsc:.6g} ratio={r:.6g}")
print(f"\n非 Quant 直连的 Dequant ({len(unpaired)}):")
for x, pt, dsc in unpaired[:15]:
    print(f"    {x}  <- {pt}  deq_scale={dsc}")

# ---- Q4: MatMul 权重 dtype ----
mm = [n for n in g.node if n.op_type == "MatMul"]
dtc = Counter()
for n in mm:
    w = n.input[1] if len(n.input) >= 2 else ""
    if w in inits:
        dtc[inits[w].data_type] += 1
print(f"\nMatMul total={len(mm)}, 权重 dtype: {dict(dtc)} (1=fp32 2=uint8 3=int8)")

# MatMul 输入路径：A 是否来自 AscendQuant
mm_from_q = sum(1 for n in mm if producer.get(n.input[0], None) is not None
                and producer[n.input[0]].op_type == "AscendQuant")
print(f"MatMul A 输入来自 AscendQuant: {mm_from_q}/{len(mm)}")

# Conv 权重 dtype（如有）
cv = [n for n in g.node if n.op_type == "Conv"]
cdtc = Counter()
for n in cv:
    w = n.input[1] if len(n.input) >= 2 else ""
    if w in inits:
        cdtc[inits[w].data_type] += 1
print(f"Conv total={len(cv)}, 权重 dtype: {dict(cdtc)}")

# int8 权重值域采样
int8_ws = [n.input[1] for n in mm if n.input[1] in inits and inits[n.input[1]].data_type == 3]
if int8_ws:
    arr = numpy_helper.to_array(inits[int8_ws[0]])
    print(f"int8 权重示例 {int8_ws[0].split('/')[-1]}: dtype={arr.dtype} "
          f"min={arr.min()} max={arr.max()}")

# ---- Dequant scale 数值分布（非直连的，可能融合了权重 scale）----
dsc_list = []
for n in dequants:
    sname = n.input[1]
    if sname in inits:
        a = numpy_helper.to_array(inits[sname])
        if np.size(a) == 1:
            dsc_list.append(float(np.ravel(a)[0]))
dsc_list.sort(reverse=True)
print(f"\nDequant scale top10: {[f'{s:.4g}' for s in dsc_list[:10]]}")
print(f"Dequant scale min:    {dsc_list[-1]:.4g}" if dsc_list else "no deq scales")
