# -*- coding: utf-8 -*-
"""检验: S uint64 是否为 fp32 位模式编码 (零扩展 32bit).

board ?= acc * fp32_from_bits(S[o])
"""
import json
from pathlib import Path

import numpy as np
import onnx

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
acc = np.load(RUNS / "faithful_acc_f4_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer} if False else {}
from onnx import numpy_helper
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

for r in [72, 79]:
    tap = meta[r]["tap"]
    b = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]
    a = np.asarray(acc[tap], dtype=np.float64)[0]
    y = np.asarray(fp[tap], dtype=np.float64)[0]
    S = qinit[qprod[tap].input[1]]  # uint64 (C,)
    name = tap.split("stages.0/")[-1][:30]
    print(f"\n===== row {r} {name} =====")
    print(f"  S[:4] uint64 = {S[:4]}")
    print(f"  S[:4] hex    = {[hex(v) for v in S[:4]]}")
    # 位模式解释
    S_bits = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    S_f32 = S_bits.view(np.float32).astype(np.float64)
    print(f"  fp32_from_bits(S[:4]) = {S_f32[:4]}")
    # fit 对照
    C = b.shape[0]
    fit = np.array([np.median(y[o] / a[o]) if np.abs(a[o]).max() > 1e-3 else np.nan
                    for o in range(C)])
    print(f"  fit[:4] (Y/acc) = {fit[:4]}")
    print(f"  S_f32/fit: med={np.nanmedian(S_f32/fit):.4f} p10={np.nanpercentile(S_f32/fit,10):.4f} "
          f"p90={np.nanpercentile(S_f32/fit,90):.4f}")
    # R²: board vs acc * S_f32
    pred = a * S_f32[:, None, None]
    sst = ((b - b.mean()) ** 2).sum()
    r2 = 1 - ((b - pred) ** 2).sum() / sst
    pr = pred.ravel()
    m = np.abs(pr) > 1e-9
    slope = np.median(b.ravel()[m] / pr[m])
    print(f"  R²(board vs acc*S_f32) = {r2:.5f}  slope={slope:.4f}")
    # 也对照 fp16 位模式?
    S_f16 = (S.astype(np.uint64) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    print(f"  fp16_from_bits(S[:4]) = {S_f16[:4]} (若非 0/inf 有意义)")
