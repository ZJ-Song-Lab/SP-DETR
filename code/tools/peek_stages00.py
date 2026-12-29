# -*- coding: utf-8 -*-
"""侦察 stages.0.0 段节点结构 (cv1/cv2/m.0 拓扑)。"""
from pathlib import Path

import onnx

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
g = m.graph
inits = {i.name for i in g.initializer}
for n in g.node:
    if n.name and "stages.0.0" in n.name:
        ins = ",".join(i.split("/")[-1][:22] + ("*" if i in inits else "")
                       for i in n.input)
        nm = n.name.split("/")[-1]
        out = n.output[0].split("/")[-1][:30] if n.output else "?"
        print(f"{n.op_type:16s} {nm:30s} ({ins}) -> {out}")
