# -*- coding: utf-8 -*-
"""检验: ATC 对 Conv 用的反量化 scale vs per-channel sw 的关系.

对 8 条 Conv 链: ratio_o = median(board_o / simA_o)  (逐输出通道)
若 ratio_o * sw_o ≈ 常数 -> ATC 用统一 scale (=常数/sw_o 的倒数结构),
   即 ATC 忽略 per-channel, 用了单一 sw -> 修法: Wq 重量化为 per-layer 或加修正 Mul.
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
simA = np.load(RUNS / "sim_int8all_000011.npz")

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

for r in range(72, 80):
    tap = meta[r]["tap"]
    key = f"out_{r + 2}"
    b = np.asarray(board[key], dtype=np.float64)
    s = np.asarray(simA[tap], dtype=np.float64)
    dq = qprod.get(tap)
    conv = qprod.get(dq.input[0])
    q = qprod.get(conv.input[0])
    sa = next(a.f for a in q.attribute if a.name == "scale")
    Wq = qinit[conv.input[1]].astype(np.float64)
    S = float(np.ravel(qinit[dq.input[1]])[0]) if dq.input[1] in qinit else np.nan
    cfp = fp_nodes.get(conv.name)
    W = fp_inits[cfp.input[1]].astype(np.float64)
    m = (np.abs(W) > 1e-12) & (np.abs(Wq) > 0)
    sw = np.array([np.median(Wq[o][m[o]] / W[o][m[o]]) if m[o].any() else np.nan
                  for o in range(W.shape[0])])

    C = b.shape[1]
    bch, sch = b[0].reshape(C, -1), s[0].reshape(C, -1)
    ratio = np.array([np.median(bch[o] / sch[o])
                      if np.abs(sch[o]).max() > np.abs(sch[o]).max() * 1e-3 else np.nan
                      for o in range(C)])
    ok = np.isfinite(ratio) & np.isfinite(sw)
    rs = ratio[ok] * sw[ok]
    name = tap.split("stages.0/")[-1][:36]
    print(f"row {r} {name:38s} S={S:.4g} sa={sa:.4g}")
    print(f"   ratio    : med={np.nanmedian(ratio):>9.4f} p10={np.nanpercentile(ratio,10):>8.4f} "
          f"p90={np.nanpercentile(ratio,90):>8.4f}")
    print(f"   ratio*sw : med={np.median(rs):>9.2f} p10={np.percentile(rs,10):>8.2f} "
          f"p90={np.percentile(rs,90):>8.2f}  (常数=>ATC用统一scale)")
    print(f"   sw*sa*S  : {np.nanmedian(sw) * sa * S:>9.4g}   1/(sw*sa) med={1 / (np.nanmedian(sw) * sa):>9.4g}")
