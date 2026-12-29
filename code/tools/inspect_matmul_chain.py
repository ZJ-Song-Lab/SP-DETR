# -*- coding: utf-8 -*-
"""打印 MatMul/Gemm tap 链的结构样例, 确认 Quant->MatMul->Add->Dequant 拓扑与参数提取."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

for r in (0, 4, 80, 88, 92, 99):
    t = tmeta[r]
    dq = qprod[t["tap"]]
    print(f"=== row {r}: {t['tap'][-70:]}")
    print(f"  Dequant inputs: {dq.input}")
    prev = qprod[dq.input[0]]
    print(f"  prev op={prev.op_type} name={prev.name}")
    print(f"    inputs: {[i[-45:] for i in prev.input]}")
    if prev.op_type == "Add":
        mm = qprod[prev.input[0]] if prev.input[0] in qprod else qprod[prev.input[1]]
        bias_name = prev.input[1] if prev.input[0] in qprod else prev.input[0]
        print(f"    bias init: {bias_name[-40:]} shape={qinit[bias_name].shape if bias_name in qinit else 'N/A'}")
    else:
        mm = prev
    print(f"  mm op={mm.op_type} name={mm.name}")
    print(f"    inputs: {[i[-45:] for i in mm.input]}")
    for i, nm in enumerate(mm.input):
        if nm in qinit:
            print(f"      [{i}] init shape={qinit[nm].shape} dtype={qinit[nm].dtype}")
        else:
            p = qprod.get(nm)
            print(f"      [{i}] prod by {p.op_type if p else '?'} attrs="
                  f"{[(a.name, a.i if a.type == 2 else a.f) for a in (p.attribute if p else [])][:5]}")
    S = qinit[dq.input[1]]
    print(f"  S: dtype={S.dtype} shape={S.shape} value[:4]="
          f"{(S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32)[:4] if S.dtype in (np.int64,) else S.ravel()[:4]}")
