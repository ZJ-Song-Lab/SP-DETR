# -*- coding: utf-8 -*-
"""cv1/cv2 Conv 量化链饱和诊断: X*sa 分布 vs [-128,127], 理想 int8 误差来源。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

fp = np.load(RUNS / "tap_fp32_000011_all.npz")
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
import json
metas = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
outkey = {t["tap"]: f"out_{i + 2}" for i, t in enumerate(metas)}

TAPS = [
    "/backbone/backbone.0/projector/stages.0/stages.0.0/cv1/conv/Conv_output_0",
    "/backbone/backbone.0/projector/stages.0/stages.0.0/cv2/conv/Conv_output_0",
    "/transformer/enc_output.0/Add_output_0",
]

for tap in TAPS:
    dq = prod[tap]
    S = float(np.ravel(inits[dq.input[1]])[0])
    prev = prod[dq.input[0]]
    if prev.op_type == "Add":
        xname, bq = prev.input[0], inits[prev.input[1]]
        calc = prod[xname]
    else:
        xname, bq, calc = dq.input[0], None, prev
    q = prod[calc.input[0]]
    sa = offa = None
    for a in q.attribute:
        if a.name == "scale":
            sa = a.f
        elif a.name == "offset":
            offa = a.f
    print("=" * 96)
    print(f"[{tap.split('/')[-3]}/{tap.split('/')[-2]}] op={calc.op_type}")
    print(f"  sa={sa:.6g} offa={offa} S={S:.6g} eff={sa * S:.6g} "
          f"(eff=1 才无缩放)")
    X = np.asarray(fp[tap if tap in fp.files else xname], np.float64)
    # tap 名在 fp npz 里对应的是 Dequant 输出的真值; Quant 输入真值:
    xin_fp = None
    for cand in (q.input[0], q.input[0] + "_output_0"):
        if cand in fp.files:
            xin_fp = fp[cand]
            break
    if xin_fp is not None:
        v = np.asarray(xin_fp, np.float64) * sa + (offa or 0)
        sat_hi = (v > 127).mean() * 100
        sat_lo = (v < -128).mean() * 100
        print(f"  Quant 输入真值: range[{xin_fp.min():.3f},{xin_fp.max():.3f}] "
              f"*sa 后 range[{v.min():.1f},{v.max():.1f}] "
              f"饱和 hi={sat_hi:.2f}% lo={sat_lo:.2f}%")
        q8 = np.clip(np.round(v), -128, 127)
        print(f"  量化步长 1/sa={1 / sa:.4g} (输入 std={xin_fp.std():.4g} -> "
              f"{xin_fp.std() * sa:.1f} 级)")
    # board vs fp32 数值分布
    b = np.asarray(board[outkey[tap]], np.float64)
    f = np.asarray(fp[tap], np.float64)
    print(f"  board: range[{b.min():.3f},{b.max():.3f}] std={b.std():.4f}")
    print(f"  fp32 : range[{f.min():.3f},{f.max():.3f}] std={f.std():.4f}")
    print(f"  corr={np.corrcoef(b.ravel(), f.ravel())[0, 1]:+.4f} "
          f"relerr={np.abs(b - f).mean() / np.abs(f).mean():.3f}")
    # 逐通道 corr (cv 是 Conv, 输出通道维?)
    if b.ndim == 4:  # NCHW
        B, C, H, W = b.shape
        bc = b.reshape(C, -1)
        fc = f.reshape(C, -1)
        cc = [np.corrcoef(bc[c], fc[c])[0, 1] for c in range(C)]
        cc = np.array(cc)
        print(f"  逐通道 corr: min={cc.min():.3f} p25={np.percentile(cc, 25):.3f} "
              f"med={np.median(cc):.3f} max={cc.max():.3f}")
