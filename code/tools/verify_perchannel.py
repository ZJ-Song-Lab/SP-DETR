# -*- coding: utf-8 -*-
"""验证 Conv 链 per-channel scale 错乱假设.

对 stages.0.0 的 8 条 Conv 链 (row 72-79):
  acc = faithful (q@Wq 整数域, fp32 真值输入)
  board = 板上 tap
  Y = fp32 真值
逐输出通道: k_o = median(board_o/acc_o), fit_o = median(Y_o/acc_o)
  - k_o 分散 -> ATC 用了 per-channel 有效 scale? 还是标量?
  - fit_o 分散 -> 理论上就该 per-channel (per-channel 权重量化)
  - k_o / fit_o -> board 的逐通道相对误差; 若 ~1 则 board 正确
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
acc = np.load(RUNS / "faithful_acc_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

# int8 图: 取 8 条链的 Wq (per-channel sw)
mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

print(f"{'row':>3} {'k_med':>7} {'k_p10':>7} {'k_p90':>7} {'k/f_min':>8} {'k/f_p90':>8} "
      f"{'k/f_max':>8} {'sw_p90/p10':>10}  tap")
for r in range(72, 80):
    t = meta[r]
    tap = t["tap"]
    key = f"out_{r + 2}"
    if key not in board.files or tap not in acc.files or tap not in fp.files:
        print(f"{r} MISSING")
        continue
    b = np.asarray(board[key], dtype=np.float64)
    a = np.asarray(acc[tap], dtype=np.float64)
    y = np.asarray(fp[tap], dtype=np.float64)
    if b.shape != a.shape:
        print(f"{r} SHAPE {b.shape} vs {a.shape}")
        continue
    # (1, C, H, W) -> 通道维 C
    C = b.shape[1]
    bch = b[0].reshape(C, -1)
    ach = a[0].reshape(C, -1)
    ych = y[0].reshape(C, -1)
    k = np.array([np.median(bch[o] / ach[o]) if np.abs(ach[o]).max() > 1e-6 else np.nan
                  for o in range(C)])
    fit = np.array([np.median(ych[o] / ach[o]) if np.abs(ach[o]).max() > 1e-6 else np.nan
                    for o in range(C)])
    ok = np.isfinite(k) & np.isfinite(fit) & (np.abs(fit) > 1e-12)
    kf = (k / fit)[ok]
    # 图内 per-channel sw (Wq / W_fp32)
    dq = qprod.get(tap)
    conv = qprod.get(dq.input[0])
    Wq = qinit[conv.input[1]].astype(np.float64)
    # fp32 W: 名字同 conv.input[1] 但在 fp32 图 -> 从 fp32 initializer 找
    # (fp32 图同名节点权重名可能不同, 用名字后缀匹配)
    sw = None
    mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
    fp_inits = {i.name: numpy_helper.to_array(i) for i in mfp.graph.initializer}
    for nm, arr in fp_inits.items():
        if nm.endswith(conv.input[1].split(".")[-1]) and arr.shape == Wq.shape and \
           nm.split(".weight")[0].endswith(conv.input[1].split("/weight")[0].split("/")[-1]):
            pass
    # 简化: 直接用 conv 名找 fp32 同名节点
    fp_nodes = {n.name: n for n in mfp.graph.node if n.name}
    cfp = fp_nodes.get(conv.name)
    if cfp is not None and cfp.input[1] in fp_inits:
        W = fp_inits[cfp.input[1]].astype(np.float64)
        m = (np.abs(W) > 1e-12) & (np.abs(Wq) > 0)
        sw = np.array([np.median(Wq[o][m[o]] / W[o][m[o]]) if m[o].any() else np.nan
                       for o in range(W.shape[0])])
    swratio = (np.nanpercentile(sw, 90) / np.nanpercentile(sw, 10)) if sw is not None else np.nan
    print(f"{r:>3} {np.nanmedian(k):>7.4g} {np.nanpercentile(k,10):>7.4g} "
          f"{np.nanpercentile(k,90):>7.4g} {kf.min():>8.4f} {np.percentile(kf,90):>8.4f} "
          f"{kf.max():>8.4f} {swratio:>10.3f}  {tap.split('stages.0/')[-1][:40]}")
    if r == 79:
        print("   [cv2 逐通道 k (前 16)]:", np.round(np.nanmedian(k) and k[:16], 3))
        print("   [cv2 逐通道 fit (前 16)]:", np.round(fit[:16], 6))
        print("   [cv2 逐通道 k/fit (前 16)]:", np.round(kf[:16], 3))
        print(f"   [cv2 sw per-channel (前 16)]: {None if sw is None else np.round(sw[:16], 4)}")
        print(f"   [cv2 S initializer]: {t['S']:.6g}, sa={t['sa']}")
