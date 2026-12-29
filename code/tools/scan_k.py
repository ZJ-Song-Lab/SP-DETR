# -*- coding: utf-8 -*-
"""扫描 ATC Dequant 公式: board ?= acc * S[o] / 2^k, 找最优 k 与残差.

S 是 uint64 per-channel 向量 (~9.6e8 定点). 若存在 k 使 R²~1 -> 公式定;
若不 -> ATC 执行非标准 (饱和/fp16/错位).
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
acc = np.load(RUNS / "faithful_acc_f4_000011.npz")

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

for r in [72, 79]:
    tap = meta[r]["tap"]
    key = f"out_{r + 2}"
    b = np.asarray(board[key], dtype=np.float64)[0]  # (C,H,W)
    a = np.asarray(acc[tap], dtype=np.float64)[0]
    dq = qprod[tap]
    S = qinit[dq.input[1]].astype(np.float64)  # (C,)
    C = b.shape[0]
    name = tap.split("stages.0/")[-1][:30]
    print(f"\n===== row {r} {name}  S range [{S.min():.4g}, {S.max():.4g}] =====")
    # 全层扫 k
    print(f"  {'k':>3} {'R²':>8} {'slope':>10} {'med|res|/std':>12}")
    for k in range(30, 46):
        pred = a * S[:, None, None] / (2.0 ** k)
        sst = ((b - b.mean()) ** 2).sum()
        sse = ((b - pred) ** 2).sum()
        r2 = 1 - sse / sst
        pr = pred.ravel()
        slope = np.median(b.ravel()[np.abs(pr) > 1e-6] / pr[np.abs(pr) > 1e-6]) \
            if (np.abs(pr) > 1e-6).any() else np.nan
        print(f"  {k:>3} {r2:>8.5f} {slope:>10.4f} "
              f"{np.median(np.abs(b - pred)) / b.std():>12.4f}")
    # 逐通道最优 k 分布 (k=38 附近找)
    best_ks = []
    for o in range(0, C, max(1, C // 32)):
        if np.abs(a[o]).max() < 1e-2:
            continue
        r2s = []
        for k in range(30, 46):
            pred = a[o] * S[o] / 2.0 ** k
            sst = ((b[o] - b[o].mean()) ** 2).sum()
            if sst < 1e-20:
                continue
            r2s.append((1 - ((b[o] - pred) ** 2).sum() / sst, k))
        if r2s:
            best_ks.append(max(r2s)[1])
    if best_ks:
        print(f"  逐通道最优 k: {sorted(best_ks)}")
