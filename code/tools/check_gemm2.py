# -*- coding: utf-8 -*-
"""Gemm 链对比的 sanity check: 属性/形状/转置方向/统计量."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
tap_idx = {t["tap"]: i for i, t in enumerate(meta)}

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

brd = np.load(RUNS / "tap_board_fixed4_000011.npz")

for r in (88, 98):
    tap = meta[r]["tap"]
    dq = qprod[tap]
    gemm = qprod[dq.input[0]]
    qn = qprod[gemm.input[0]]
    print(f"=== row {r}: {tap}")
    print(f"  Gemm 节点名: {gemm.name}")
    print(f"  Gemm inputs: {list(gemm.input)}")
    print(f"  Gemm 属性: {[(a.name, onnx.helper.get_attribute_value(a)) for a in gemm.attribute]}")
    print(f"  Dequant inputs: {list(dq.input)}")
    B = np.asarray(brd[f"out_{r+2}"])
    print(f"  board B: shape={B.shape} dtype={B.dtype} mean={B.mean():.4f} std={B.std():.4f}")
    # B 的下游是什么
    downs = [n for n in gq.node if tap in n.input]
    print(f"  B 的下游: {[(n.op_type, n.name) for n in downs]}")
    # Quant 输入的来源链
    xin = qn.input[0]
    print(f"  Quant 输入: {xin}")
    p = qprod.get(xin)
    chain = []
    cur, depth = p, 0
    while cur is not None and depth < 6:
        chain.append(f"{cur.op_type}({(cur.name or '')[-40:]})")
        cur = qprod.get(cur.input[0]) if cur.input else None
        depth += 1
    print(f"  输入链: {' <- '.join(chain)}")
    # X 的 board tap 是否存在(Quant 输入或 Gemm 前面是否有 tap)
    for nm, idx in tap_idx.items():
        if nm == xin:
            print(f"  Quant 输入本身是 tap row {idx}")
    print()
