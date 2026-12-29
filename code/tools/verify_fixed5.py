# -*- coding: utf-8 -*-
"""快查: fixed5 手术后 8 条链的 xin 来源 + 本地 Conv 数学验证.

验证逻辑: 新 fp32 Conv(xin) 的输出应 == fp32 图同名 tap 值 (W/属性全同,
唯一差异是 xin 来自 int8 上游 Dequant 输出 vs fp32 上游).
本地用 ORT 单算子仿真: xin 取 faithful_acc (理想int8) 或图输入.
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed5.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
META = RUNS / "tap_meta_all_fixed4.json"

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n
metas = json.loads(META.read_text())["taps"]

mfp = onnx.load(str(FP32))
gfp = mfp.graph
prod_fp = {}
for n in gfp.node:
    for o in n.output:
        if o:
            prod_fp[o] = n

# 输入数据源
acc = np.load(RUNS / "faithful_acc_000011.npz")
fp_tap = np.load(RUNS / "tap_fp32_000011_all.npz")
xin_npz = np.load(RUNS / "tap_in_000011.npz") if (RUNS / "tap_in_000011.npz").exists() else None
x0 = np.load(RUNS / "dump_input_000011.npy")

print("row  xin名  xin生产者  int8图输入shape")
for r in range(72, 80):
    tap = metas[r]["tap"]
    conv = prod[tap]
    assert conv.op_type == "Conv" and len(conv.input) == 2, (r, conv.op_type)
    xin = conv.input[0]
    p = prod.get(xin)
    pinfo = f"{p.op_type}:{(p.name or '')[:40]}" if p is not None else "图输入/initializer"
    print(f"{r}  {xin[:60]:62s}  {pinfo}")
