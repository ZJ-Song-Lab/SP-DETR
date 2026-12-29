# -*- coding: utf-8 -*-
"""探查: probe 主干子图完整节点列表 + m.0.cv1 quant 参数 + opset."""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = __import__("json").loads((RUNS / "probe_meta.json").read_text())
probe = meta["probe"]

m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
g = m.graph
print("opset:", [(o.domain, o.version) for o in m.opset_import], "ir:", m.ir_version)
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

# 从 probe[9] (Split_output_1) 反向收集完整节点 (含所有 input)
seen, stack, nodes = set(), [probe[9]], []
while stack:
    nm = stack.pop()
    if nm in inits or nm in seen:
        continue
    seen.add(nm)
    p = prod.get(nm)
    if p is None or p.op_type == "AscendDequant":
        continue
    nodes.append(p)
    stack.extend(p.input)

# 拓扑排序: 按原图顺序过滤
order = {id(n): i for i, n in enumerate(g.node)}
snodes = sorted(nodes, key=lambda n: order[id(n)])
print(f"\n主干子图节点 ({len(snodes)}):")
for n in snodes:
    attrs = {a.name: (list(a.ints) if a.ints else a.i if a.type == onnx.AttributeProto.INT
                     else a.f if a.type == onnx.AttributeProto.FLOAT else "?")
             for a in n.attribute}
    ins = []
    for i in n.input:
        if i in inits:
            a = numpy_helper.to_array(inits[i])
            ins.append(f"[init {a.shape} {a.dtype}]")
        else:
            ins.append(i[-40:])
    print(f"  {n.op_type:12s} {attrs} in={ins}")

# m.0.cv1 quant 参数 (row 73 链)
qm = __import__("json").loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
r73 = qm[73]
print(f"\nrow73: sa={r73['sa']}, offa={r73['offa']}, S={r73['S']}")
tap73 = r73["tap"]
dq = prod[tap73]
conv = prod[dq.input[0]]
qn = prod[conv.input[0]]
print("m.0.cv1 conv:", conv.name)
print("  attrs:", {a.name: list(a.ints) if a.ints else (a.i if a.type == onnx.AttributeProto.INT else a.f)
                   for a in conv.attribute})
W = numpy_helper.to_array(inits[conv.input[1]])
print("  W:", W.shape, W.dtype)
# m.0.cv1 conv 的输入 (Split_output_1 经 AscendQuant)
q_in = qn.input[0]
print("  conv input:", q_in[-50:], "producer:", prod[q_in].op_type if q_in in prod else "?")

# row72 (cv1/conv) 参数对照
r72 = qm[72]
tap72 = r72["tap"]
print(f"\nrow72 tap: ...{tap72[-60:]} sa={r72['sa']}, S={r72['S']}")
