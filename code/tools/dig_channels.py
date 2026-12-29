# -*- coding: utf-8 -*-
"""逐通道深挖 8 条 Conv 链: board = acc × eff_o 到底怎么了.

eff_o = median(board_o/acc_o)   (ATC 实际执行的 per-channel 反量化 scale)
fit_o = median(Y_o/acc_o)       (理论正确的 per-channel scale ≈ 1/(sa*sw_o))
看: eff_o*sw_o 是否常数, eff_o/fit_o 是否 = sw_o/sw_u, 饱和通道特征.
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
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n
mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
fp_inits = {i.name: numpy_helper.to_array(i) for i in mfp.graph.initializer}
fp_nodes = {n.name: n for n in mfp.graph.node if n.name}

for r in [72, 73, 79]:  # 代表: cv1 / 最烂 m.0/cv1 / cv2
    tap = meta[r]["tap"]
    key = f"out_{r + 2}"
    b = np.asarray(board[key], dtype=np.float64)
    a = np.asarray(acc[tap], dtype=np.float64)
    y = np.asarray(fp[tap], dtype=np.float64)
    dq = qprod.get(tap)
    conv = qprod.get(dq.input[0])
    q = qprod.get(conv.input[0])
    sa = next(a.f for a in q.attribute if a.name == "scale")
    offa = next((a.f for a in q.attribute if a.name == "offset"), 0.0)
    S = float(np.ravel(qinit[dq.input[1]])[0])
    Wq = qinit[conv.input[1]].astype(np.float64)
    W = fp_inits[fp_nodes[conv.name].input[1]].astype(np.float64)
    msk = (np.abs(W) > 1e-12) & (np.abs(Wq) > 0)
    sw = np.array([np.median(Wq[o][msk[o]] / W[o][msk[o]]) if msk[o].any() else np.nan
                  for o in range(W.shape[0])])

    C = b.shape[1]
    bch, ach, ych = b[0].reshape(C, -1), a[0].reshape(C, -1), y[0].reshape(C, -1)
    eff = np.array([np.median(bch[o] / ach[o]) if np.abs(ach[o]).max() > 1e-3 else np.nan
                    for o in range(C)])
    fit = np.array([np.median(ych[o] / ach[o]) if np.abs(ach[o]).max() > 1e-3 else np.nan
                    for o in range(C)])
    corr_o = np.array([np.corrcoef(bch[o], ach[o])[0, 1]
                       if np.abs(ach[o]).max() > 1e-3 and bch[o].std() > 0 else np.nan
                       for o in range(C)])
    ok = np.isfinite(eff) & np.isfinite(fit)
    name = tap.split("stages.0/")[-1][:30]
    print(f"\n===== row {r} {name}  sa={sa:.3f} offa={offa} S={S:.4g} =====")
    print(f"  acc 范围: [{a.min():.1f}, {a.max():.1f}] std={a.std():.2f}")
    print(f"  board: eff med={np.nanmedian(eff):.4g} p10={np.nanpercentile(eff,10):.4g} "
          f"p90={np.nanpercentile(eff,90):.4g}")
    print(f"  fit  : med={np.nanmedian(fit):.4g} p10={np.nanpercentile(fit,10):.4g} "
          f"p90={np.nanpercentile(fit,90):.4g}")
    print(f"  eff*sw: med={np.nanmedian((eff*sw)[ok]):.4g} p10={np.nanpercentile((eff*sw)[ok],10):.4g} "
          f"p90={np.nanpercentile((eff*sw)[ok],90):.4g}  (常数=>ATC统一sw)")
    print(f"  fit*sw: med={np.nanmedian((fit*sw)[ok]):.4g} p10={np.nanpercentile((fit*sw)[ok],10):.4g} "
          f"p90={np.nanpercentile((fit*sw)[ok],90):.4g}  (理论≈1/sa)")
    print(f"  eff/fit: med={np.nanmedian((eff/fit)[ok]):.4g} p10={np.nanpercentile((eff/fit)[ok],10):.4g} "
          f"p90={np.nanpercentile((eff/fit)[ok],90):.4g}")
    print(f"  逐通道 corr(board,acc): med={np.nanmedian(corr_o):.4f} "
          f"p10={np.nanpercentile(corr_o,10):.4f} p90={np.nanpercentile(corr_o,90):.4f}")
    # 饱和检测: board 通道里 0 占比
    zfrac = np.array([(bch[o] == 0).mean() for o in range(C)])
    print(f"  board 通道全 0 占比: {(zfrac > 0.99).mean()*100:.1f}%  "
          f">50% 0 占比: {(zfrac > 0.5).mean()*100:.1f}%")
    # acc*eff*S/2^k 检查: 对最差通道打印细节
    worst = np.nanargmin(np.abs(eff / fit) - 1) if ok.any() else 0
    print(f"  [样例通道] eff={eff[worst]:.4g} fit={fit[worst]:.4g} sw={sw[worst]:.2f} "
          f"corr={corr_o[worst]:.4f}")
    print(f"              acc[:5]={np.round(ach[worst][:5], 1)}")
    print(f"              board[:5]={np.round(bch[worst][:5], 4)}")
    print(f"              Y[:5]={np.round(ych[worst][:5], 4)}")
