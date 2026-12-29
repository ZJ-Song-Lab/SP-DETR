# -*- coding: utf-8 -*-
"""board(fixed4) vs simA(理想int8全链仿真) 逐链对比.

simA 已含激活+权重量化误差 (fp32 bias + 精确 scale + 全链传导).
board 与 simA 的差异 = 纯执行语义差异 (bias_q 编码 / Dequant S 编码 / 累加器).
找: corr 骤降处或 ratio 系统性偏离处 = 真 bug 位置.
"""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
simA = np.load(RUNS / "sim_int8all_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

print(f"{'#':>3} {'corr_bs':>8} {'ratio_bs':>9} {'std_b':>8} {'std_sim':>8} "
      f"{'std_f':>8} {'corr_bf':>8} {'corr_sf':>8}  tap")
bad = []
rows_all = []
for i, t in enumerate(meta):
    key = f"out_{i + 2}"
    tap = t["tap"]
    if key not in board.files or tap not in simA.files or tap not in fp.files:
        continue
    b = np.asarray(board[key], dtype=np.float64)
    a = np.asarray(simA[tap], dtype=np.float64)
    f = np.asarray(fp[tap], dtype=np.float64)
    if b.shape != a.shape or b.size < 4:
        continue
    br, ar, fr = b.ravel(), a.ravel(), f.ravel()
    corr_bs = float(np.corrcoef(br, ar)[0, 1]) if br.std() > 0 and ar.std() > 0 else np.nan
    m = np.abs(ar) > (np.abs(ar).max() * 1e-3)
    ratio_bs = float(np.median(br[m] / ar[m])) if m.any() else np.nan
    corr_bf = float(np.corrcoef(br, fr)[0, 1]) if fr.std() > 0 else np.nan
    corr_sf = float(np.corrcoef(ar, fr)[0, 1]) if fr.std() > 0 else np.nan
    rows_all.append((i, tap, corr_bs, ratio_bs, br.std(), ar.std(), fr.std(),
                     corr_bf, corr_sf))
    flag = (not corr_bs > 0.995) or not (0.9 < ratio_bs < 1.1)
    if flag:
        bad.append(i)
        print(f"{i:>3} {corr_bs:>8.4f} {ratio_bs:>9.4f} {br.std():>8.3f} {ar.std():>8.3f} "
              f"{fr.std():>8.3f} {corr_bf:>8.4f} {corr_sf:>8.4f}  {tap[:72]}")

print(f"\n异常链 (corr_bs<0.995 或 ratio_bs 偏离1): {len(bad)} / {len(rows_all)}")

# std 比值分布
print("\nstd_b/std_sim 分布 (幅度执行差异):")
rr = np.array([r[4] / r[5] if r[5] > 0 else np.nan for r in rows_all])
rr = rr[np.isfinite(rr)]
print(f"  min={rr.min():.3f} p10={np.percentile(rr,10):.3f} 中位={np.median(rr):.3f} "
      f"p90={np.percentile(rr,90):.3f} max={rr.max():.3f}")
dev = [(r[0], r[1], r[4] / r[5]) for r in rows_all
       if r[5] > 0 and not 0.9 < r[4] / r[5] < 1.1]
print(f"  std 比 偏离 [0.9,1.1] 的链: {len(dev)}")
for i, tap, v in dev[:15]:
    print(f"    row {i}: std比={v:.4f}  {tap[:66]}")
