# -*- coding: utf-8 -*-
"""整图 V7 模拟 vs board: 全图损坏地图 (104 taps)."""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
ideal = np.load(RUNS / "fullsim_V7_000011.npz")
brd = np.load(RUNS / "tap_board_fixed4_000011.npz")

print(f"{'row':>4s} {'corr':>8s} {'slope':>7s} {'maxd':>9s}  {'层':6s} 链名")
bad = []
for r, t in enumerate(tmeta):
    a = np.asarray(ideal[f"out_{r+2}"], dtype=np.float64).ravel()
    b = np.asarray(brd[f"out_{r+2}"], dtype=np.float64).ravel()
    if a.shape != b.shape:
        print(f"{r:4d} SHAPE {a.shape} vs {b.shape}  {t['tap'][-50:]}")
        continue
    cc = np.corrcoef(a, b)[0, 1]
    m = np.abs(a) > 1e-9
    slope = float(np.median(b[m] / a[m])) if m.any() else float("nan")
    md = float(np.abs(a - b).max())
    flag = ""
    if not np.isfinite(cc) or cc < 0.99 or not (0.9 < slope < 1.1):
        bad.append(r)
        flag = " <<<"
    # 只打印异常 + 每 8 行采样正常
    if flag or r % 8 == 0:
        tap = t["tap"]
        layer = tap.split("/")[-2] if len(tap.split("/")) > 2 else ""
        print(f"{r:4d} {cc:8.4f} {slope:7.3f} {md:9.2f}  {layer[:6]:6s} "
              f"{'/'.join(tap.split('/')[-3:]):42s}{flag}")
print(f"\nV7 异常链共 {len(bad)}: {bad}")
