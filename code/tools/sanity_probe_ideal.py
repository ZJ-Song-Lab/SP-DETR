# -*- coding: utf-8 -*-
"""sanity: probe ideal 链 vs fp32 图同名张量 (提前验证 rebuild 实现正确性).

ideal 链起点 = board row72 tap (含 int8 conv 误差), 若 rebuild 实现正确,
各中间量与 fp32 参照应高度相关 (corr>0.999).
"""
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
ideal = np.load(RUNS / "probe_ideal_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

# fp32 npz 键是 tap 名 (含/), ideal npz 键被替换为 _ —— 用名字后缀匹配
print(f"ideal keys: {len(ideal.files)}, fp32 keys: {len(fp.files)}")
n_ok = 0
for k in ideal.files:
    a = ideal[k].astype(np.float64)
    # 找 fp32 中后缀匹配的键
    suf = k.split("_output_0")[0].split("_")[-3:]
    cand = [fk for fk in fp.files if all(s in fk for s in suf)]
    if not cand:
        print(f"  {k[-60:]}: 无 fp32 匹配")
        continue
    b = np.asarray(fp[cand[0]], dtype=np.float64)
    if a.shape != b.shape:
        print(f"  {k[-60:]}: shape {a.shape} vs {b.shape}")
        continue
    cc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    print(f"  {k[-60:]}: corr={cc:.6f} shape={a.shape}")
    n_ok += 1
print(f"\nmatched {n_ok}")
