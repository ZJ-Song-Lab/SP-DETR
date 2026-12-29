# -*- coding: utf-8 -*-
"""验证 Gemm 转置假设与 Conv per-channel 假设。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m8 = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
m0 = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
g8, g0 = m8.graph, m0.graph
inits8 = {i.name: i for i in g8.initializer}
inits0 = {i.name: i for i in g0.initializer}
mm0 = {n.name: n for n in g0.node if n.name}

# Gemm: 转置假设
for n in g8.node:
    if n.op_type != "Gemm":
        continue
    w = n.input[1]
    if w not in inits8 or inits8[w].data_type != 3:
        continue
    ref = mm0[n.name]
    Wq = numpy_helper.to_array(inits8[w]).astype(np.float64)
    W0 = numpy_helper.to_array(inits0[ref.input[1]]).astype(np.float64)
    print(f"Gemm {n.name[:50]}")
    print(f"  Wq {Wq.shape}  W0 {W0.shape}")
    print("  int8 attrs:", [(a.name, a.i) for a in n.attribute
                            if a.name in ("transA", "transB", "alpha", "beta")])
    print("  fp32 attrs:", [(a.name, a.i) for a in ref.attribute
                            if a.name in ("transA", "transB")])
    if Wq.shape == W0.T.shape:
        m = W0.T != 0
        corr_t = np.corrcoef(W0.T[m], Wq[m])[0, 1]
        A = np.stack([W0.T[m], np.ones(m.sum())], 1)
        a, b = np.linalg.lstsq(A, Wq[m], rcond=None)[0]
        r = np.abs(Wq[m] - W0.T[m] * a - b).max()
        print(f"  转置后: corr={corr_t:.4f} a={a:.2f} b={b:.3f} resid={r:.2f}")

# Conv: per-channel 假设
convs = [x for x in g8.node if x.op_type == "Conv" and x.input[1] in inits8
         and inits8[x.input[1]].data_type == 3]
for n in convs[:3]:
    ref = mm0[n.name]
    Wq = numpy_helper.to_array(inits8[n.input[1]]).astype(np.float64)  # (M,C,kH,kW)
    W0 = numpy_helper.to_array(inits0[ref.input[1]]).astype(np.float64)
    M = Wq.shape[0]
    Wq2, W02 = Wq.reshape(M, -1), W0.reshape(M, -1)
    sc = []
    for i in range(M):
        m = W02[i] != 0
        if m.sum() < 5:
            sc.append((np.nan, np.nan))
            continue
        A = np.stack([W02[i][m], np.ones(m.sum())], 1)
        a, b = np.linalg.lstsq(A, Wq2[i][m], rcond=None)[0]
        r = np.abs(Wq2[i][m] - W02[i][m] * a - b).max()
        sc.append((a, r))
    sc = np.array(sc)
    ok = np.nanmax(sc[:, 1]) < 1.5
    print(f"Conv {n.name[:55]:57s} per-ch scale "
          f"[{np.nanmin(sc[:,0]):.1f},{np.nanmax(sc[:,0]):.1f}] "
          f"resid_max={np.nanmax(sc[:,1]):.2f} -> "
          f"{'per-channel 成立' if ok else 'per-channel 也不行'}")
