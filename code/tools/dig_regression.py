# -*- coding: utf-8 -*-
"""回归分析 board = e*acc + c + board 值的量子化特征.

若 board 值是固定步长的整数倍 -> ATC 内部 int8 requant (acc*M -> clamp int8 -> *S').
若 c 显著非零 -> 存在错误 bias/offset.
"""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
acc = np.load(RUNS / "faithful_acc_f4_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

for r in [72, 79]:
    tap = meta[r]["tap"]
    key = f"out_{r + 2}"
    b = np.asarray(board[key], dtype=np.float64)
    a = np.asarray(acc[tap], dtype=np.float64)
    y = np.asarray(fp[tap], dtype=np.float64)
    C = b.shape[1]
    name = tap.split("stages.0/")[-1][:30]
    print(f"\n===== row {r} {name} =====")

    # 1) 全层回归 board = e*acc + c
    br, ar = b.ravel(), a.ravel()
    A = np.stack([ar, np.ones_like(ar)], 1)
    coef, *_ = np.linalg.lstsq(A, br, rcond=None)
    e, c = coef
    pred = A @ coef
    r2 = 1 - ((br - pred) ** 2).sum() / ((br - br.mean()) ** 2).sum()
    print(f"  全层回归: e={e:.6g} c={c:.4g} R²={r2:.4f}")

    # 2) 值的量子化步长: 最小相邻差
    vals = np.unique(br)
    if len(vals) > 10:
        dv = np.diff(vals)
        step = np.median(dv[dv > 0])
        print(f"  唯一值 {len(vals)}, 中位相邻差 step={step:.6g}")
        # 检查 step 整数倍
        k = br / step
        kdev = np.abs(k - np.round(k))
        print(f"  board/step 偏离整数的比例(<0.01): {(kdev < 0.01).mean()*100:.1f}%")
        print(f"  board/step 的整数范围: [{np.round(k.min())}, {np.round(k.max())}]")
        # Y 与 board 的步长对照
        yr = y.ravel()
        print(f"  Y (=acc*fit) 若也按此 step: Y/step 范围 [{yr.min()/step:.1f}, {yr.max()/step:.1f}]")

    # 3) 逐通道 c (offset) 分布
    cs = []
    bch, ach = b[0].reshape(C, -1), a[0].reshape(C, -1)
    for o in range(C):
        if np.abs(ach[o]).max() < 1e-3:
            continue
        Aco = np.stack([ach[o], np.ones_like(ach[o])], 1)
        co, *_ = np.linalg.lstsq(Aco, bch[o], rcond=None)
        cs.append(co)
    cs = np.array(cs)
    print(f"  逐通道回归 (n={len(cs)}): e med={np.median(cs[:,0]):.4g} "
          f"p10={np.percentile(cs[:,0],10):.4g} p90={np.percentile(cs[:,0],90):.4g}")
    print(f"                     c med={np.median(cs[:,1]):.4g} "
          f"p10={np.percentile(cs[:,1],10):.4g} p90={np.percentile(cs[:,1],90):.4g}")
    # 4) c 与 1/(sa*sw) 的关系? 无 sw 这里跳过; 看 c 是否与通道均值有关
    ych = y[0].reshape(C, -1)
    ymean = np.array([ych[o].mean() for o in range(C)])
    cvals = cs[:, 1]
    cc = np.corrcoef(cvals, ymean[:len(cvals)])[0, 1] if len(cvals) > 3 else np.nan
    print(f"  corr(c, 通道Y均值) = {cc:.4f}  (高=>offset 与内容相关=错位/饱和, 低=>固定bias)")
