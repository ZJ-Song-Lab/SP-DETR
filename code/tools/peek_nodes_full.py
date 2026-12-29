# -*- coding: utf-8 -*-
"""打印 8 条 Conv 链的完整节点定义: Quant/Conv/Dequant 的输入与属性."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: i for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

for r in [72, 73, 79]:
    tap = meta[r]["tap"]
    dq = qprod[tap]
    conv = qprod[dq.input[0]]
    q = qprod[conv.input[0]]
    print(f"\n===== row {r} {tap.split('stages.0/')[-1][:40]} =====")
    for nd in (q, conv, dq):
        print(f"  [{nd.op_type}] name={nd.name}")
        print(f"    inputs: {list(nd.input)}")
        print(f"    outputs: {list(nd.output)}")
        for a in nd.attribute:
            v = onnx.helper.get_attribute_value(a)
            if isinstance(v, bytes):
                v = v[:40]
            print(f"    attr {a.name} = {v}")
    # S initializer 详情
    sname = dq.input[1] if len(dq.input) > 1 else None
    if sname and sname in qinit:
        arr = numpy_helper.to_array(qinit[sname])
        print(f"  S init '{sname}': dtype={arr.dtype} shape={arr.shape} "
              f"val={arr.ravel()[:4]}")
    # 权重 dtype
    wname = conv.input[1]
    if wname in qinit:
        w = numpy_helper.to_array(qinit[wname])
        print(f"  W init: dtype={w.dtype} shape={w.shape} "
              f"absmax={np.abs(w).max()} 非零比例={(w != 0).mean():.3f}")
