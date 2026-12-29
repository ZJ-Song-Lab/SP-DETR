# -*- coding: utf-8 -*-
"""对比板上 tap dump 与本地 fp32 对照 + 本地忠实仿真 acc, 定位第一个崩坏层。

board npz: out_0=dets out_1=labels out_2..= tap (按 tap_meta.json 顺序)
fp32 npz : key = tap 名
acc npz  : key = tap 名 (sim_faithful_int8.py 产出, 本地 int8 累加器真值)

三方判读:
  corr(b, f)      板上输出 vs fp32 真值 -> 层是否正确
  corr(b, a)      板上输出 vs 本地 acc  -> 我的 int8 仿真语义是否正确
  eff = b/a       板上有效 dequant scale -> 与 S/scale_fit 对照解 ATC 公式
"""
import argparse
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

ap = argparse.ArgumentParser()
ap.add_argument("--board", default=RUNS / "tap_board_000011.npz")
ap.add_argument("--fp32", default=RUNS / "tap_fp32_000011.npz")
ap.add_argument("--meta", default=RUNS / "tap_meta.json")
ap.add_argument("--acc", default=RUNS / "faithful_acc_000011.npz")
ap.add_argument("--top", type=int, default=0, help="只显示最差 N 行(0=全部)")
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
    b = np.asarray(board[key], dtype=np.float64).ravel()
    if t["tap"] not in fp.files:
        rows.append((t, (b.min(), b.max()), "NO_FP32"))
        continue
    f = np.asarray(fp[t["tap"]], dtype=np.float64).ravel()
    if b.size != f.size:
        rows.append((t, (b.min(), b.max(), f.min(), f.max()),
                     f"SHAPE b={b.size} f={f.size}"))
        continue
    corr = float(np.corrcoef(b, f)[0, 1]) if b.size > 2 and b.std() > 0 else float("nan")
    m = np.abs(f) > 1e-6
    ratio = float(np.median(b[m] / f[m])) if m.any() else float("nan")
    mae = float(np.abs(b - f).mean())
    rel = float((np.abs(b - f)[m] / np.abs(f)[m]).mean()) if m.any() else float("nan")
    # 本地 acc 对比 -> 板上有效 dequant scale
    corr_ba = eff = log2_S_eff = float("nan")
    if acc_npz is not None and t["tap"] in acc_npz.files:
        av = np.asarray(acc_npz[t["tap"]], dtype=np.float64).ravel()
        if av.size == b.size and av.std() > 0:
            corr_ba = float(np.corrcoef(b, av)[0, 1])
            ma = np.abs(av) > (np.abs(av).max() * 1e-3)
            if ma.any():
                eff = float(np.median(b[ma] / av[ma]))
                Sv = t.get("S")
                if Sv and eff > 0:
                    log2_S_eff = float(np.log2(Sv / eff))
    rows.append((t, (b.min(), b.max(), f.min(), f.max(), mae, corr, ratio, rel,
                     corr_ba, eff, log2_S_eff), "OK"))

# 输出
print(f"{'#':>3} {'op':<7} {'offa':>6} {'corr':>8} {'ratio':>10} {'relerr':>8} "
      f"{'bmin':>10} {'bmax':>10} {'fmin':>10} {'fmax':>10}  tap")
bad = []
for i, (t, v, st) in enumerate(rows):
    if st == "OK":
        bmin, bmax, fmin, fmax, mae, corr, ratio, rel = v[:8]
        print(f"{i:>3} {t['op']:<7} {t['offa'] or 0:>6.1f} {corr:>8.4f} {ratio:>10.4f} "
              f"{rel:>8.4f} {bmin:>10.3f} {bmax:>10.3f} {fmin:>10.3f} {fmax:>10.3f}  "
              f"{t['tap'][:60]}")
        if not (corr > 0.98) or rel > 0.5:
            bad.append((i, t, corr, rel, ratio))
    else:
        print(f"{i:>3} {t['op']:<7} {str(t['offa']):>6}  --- {st} ---  {t['tap'][:60]}")

print(f"\n异常 tap 数: {len(bad)}")
for i, t, corr, rel, ratio in bad:
    print(f"  [{i}] {t['tap'][:80]} op={t['op']} offa={t['offa']} corr={corr:.4f} "
          f"rel={rel:.3f} ratio={ratio:.4f}")

# ---- ATC dequant 公式判读: eff vs S ----
oks = [r for r in rows if r[2] == "OK" and np.isfinite(r[1][10])]
if oks:
    print(f"\n{'#':>3} {'corr_ba':>8} {'eff(b/a)':>12} {'S':>12} {'log2(S/eff)':>12}  tap")
    for i, (t, v, st) in enumerate(rows):
        if st != "OK" or not np.isfinite(v[10]):
            continue
        bmin, bmax, fmin, fmax, mae, corr, ratio, rel, corr_ba, eff, l2 = v
        print(f"{i:>3} {corr_ba:>8.4f} {eff:>12.5g} {t['S'] or float('nan'):>12.5g} "
              f"{l2:>12.4f}  {t['tap'][:60]}")
    ls = [v[10] for _, v, _ in oks]
    print(f"\nlog2(S/eff): min={min(ls):.3f} max={max(ls):.3f} mean={np.mean(ls):.3f} "
          f"std={np.std(ls):.3f} n={len(ls)}")
    print("std≈0 -> ATC 公式 = acc*S/2^k (k=mean), 且 corr_ba 验证本地仿真语义")
