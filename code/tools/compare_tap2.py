# -*- coding: utf-8 -*-
"""全 tap 对比: board vs fp32 真值 vs 本地忠实仿真 acc, 附常数模式检测。

tap_meta_all.json 顺序 = 图拓扑序, 第一个异常链即传播源。
行残差能量比 rowres: 每行减行均值后能量/总能量, 极小 -> 板上输出为常数模式
(Quant 饱和的特征)。
"""
import argparse
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

ap = argparse.ArgumentParser()
ap.add_argument("--board", default=RUNS / "tap_board_all_000011.npz")
ap.add_argument("--fp32", default=RUNS / "tap_fp32_000011_all.npz")
ap.add_argument("--meta", default=RUNS / "tap_meta_all.json")
ap.add_argument("--acc", default=RUNS / "faithful_acc_000011.npz")
ap.add_argument("--out", default=RUNS / "compare_all_report.txt")
a = ap.parse_args()

meta = json.loads(Path(a.meta).read_text())
taps = meta["taps"]
board = np.load(a.board)
fp = np.load(a.fp32)
acc_npz = np.load(a.acc) if Path(a.acc).exists() else None

rows = []
for i, t in enumerate(taps):
    key = f"out_{i + 2}"
    if key not in board.files:
        rows.append((t, None, "MISSING"))
        continue
    b_arr = np.asarray(board[key], dtype=np.float64)
    if t["tap"] not in fp.files:
        rows.append((t, None, "NO_FP32"))
        continue
    f_arr = np.asarray(fp[t["tap"]], dtype=np.float64)
    b, f = b_arr.ravel(), f_arr.ravel()
    if b.size != f.size:
        rows.append((t, None, f"SHAPE b={b.size} f={f.size}"))
        continue
    corr = float(np.corrcoef(b, f)[0, 1]) if b.size > 2 and b.std() > 0 else float("nan")
    m = np.abs(f) > (np.abs(f).max() * 1e-3) if f.size else np.zeros_like(f, bool)
    ratio = float(np.median(b[m] / f[m])) if m.any() else float("nan")
    rel = float((np.abs(b - f)[m] / np.abs(f)[m]).mean()) if m.any() else float("nan")
    # 行残差能量比
    if b_arr.ndim >= 2:
        bm = b_arr.reshape(-1, b_arr.shape[-1])
        fm = f_arr.reshape(-1, f_arr.shape[-1])
        rr_b = float(((bm - bm.mean(0, keepdims=True)) ** 2).sum() / ((bm ** 2).sum() + 1e-30))
        rr_f = float(((fm - fm.mean(0, keepdims=True)) ** 2).sum() / ((fm ** 2).sum() + 1e-30))
    else:
        rr_b = rr_f = float("nan")
    # acc 对比
    corr_ba = eff = float("nan")
    if acc_npz is not None and t["tap"] in acc_npz.files:
        av = np.asarray(acc_npz[t["tap"]], dtype=np.float64).ravel()
        if av.size == b.size and av.std() > 0:
            corr_ba = float(np.corrcoef(b, av)[0, 1])
            ma = np.abs(av) > (np.abs(av).max() * 1e-3)
            if ma.any():
                eff = float(np.median(b[ma] / av[ma]))
    rows.append((t, (corr, ratio, rel, rr_b, rr_f, corr_ba, eff), "OK"))

# 摘要: 异常行
print(f"{'#':>3} {'op':<7} {'offa':>5} {'corr':>7} {'relerr':>7} {'rowres_b':>9} "
      f"{'rowres_f':>9} {'corr_ba':>8} {'eff/fit~':>9}  tap")
bad = []
for i, (t, v, st) in enumerate(rows):
    if st != "OK":
        print(f"{i:>3}  --- {st} ---  {t['tap'][:70]}")
        continue
    corr, ratio, rel, rr_b, rr_f, corr_ba, eff = v
    # eff 与 S 的比可近似 eff/scale_fit, 这里用 ratio(b/f 中位) 做粗对照
    flag = (not corr > 0.98) or rel > 0.5
    if flag:
        bad.append((i, t, v))
        print(f"{i:>3} {t['op']:<7} {t['offa'] or 0:>5.0f} {corr:>7.4f} {rel:>7.3f} "
              f"{rr_b:>9.5f} {rr_f:>9.5f} {corr_ba:>8.4f} {ratio:>9.4f}  {t['tap'][:70]}")
print(f"\n异常链: {len(bad)} / {len(rows)}")

# 全量表 (写文件避免刷屏)
with open(a.out, "w", encoding="utf-8") as fh:
    fh.write(f"{'#':>3} {'op':<7} {'offa':>5} {'corr':>7} {'relerr':>7} {'rowres_b':>9} "
             f"{'rowres_f':>9} {'corr_ba':>8} {'ratio':>9}  tap\n")
    for i, (t, v, st) in enumerate(rows):
        if st != "OK":
            fh.write(f"{i:>3}  --- {st} ---  {t['tap']}\n")
            continue
        corr, ratio, rel, rr_b, rr_f, corr_ba, eff = v
        fh.write(f"{i:>3} {t['op']:<7} {t['offa'] or 0:>5.0f} {corr:>7.4f} {rel:>7.3f} "
                 f"{rr_b:>9.5f} {rr_f:>9.5f} {corr_ba:>8.4f} {ratio:>9.4f}  {t['tap']}\n")
print(f"全量表: {a.out}")
