# -*- coding: utf-8 -*-
"""诊断 rows 92/102 子图 InvalidGraph: 打印子图节点找坏节点 (Reshape 旧式 attribute 等)."""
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
gin = {i.name for i in gq.input}

for r in (92, 97, 93):
    t = tmeta[r]
    dq = qprod[t["tap"]]
    prev = qprod[dq.input[0]]
    mm = qprod[prev.input[0]] if prev.op_type == "Add" else prev
    qn = qprod[mm.input[0]]
    XNAME = qn.input[0]
    seen, stack = set(), [XNAME]
    need_nodes, node_ids, tap_inputs, extra_inputs = [], set(), [], []
    while stack:
        nm = stack.pop()
        if nm in qinit or nm in seen:
            continue
        seen.add(nm)
        if nm in gin:
            extra_inputs.append(nm)
            continue
        p = qprod.get(nm)
        if p is None:
            continue
        if p.op_type == "AscendDequant":
            tap_inputs.append(nm)
            continue
        if id(p) in node_ids:
            continue
        node_ids.add(id(p))
        need_nodes.append(p)
        stack.extend(p.input)
    order = {id(n): i for i, n in enumerate(gq.node)}
    need_nodes = sorted(need_nodes, key=lambda n: order[id(n)])
    print(f"=== row {r} {t['tap'][-50:]}: {len(need_nodes)} 节点, taps={len(tap_inputs)}, extra={len(extra_inputs)}")
    for n in need_nodes:
        attrs = [(a.name, list(a.ints) if a.ints else a.i if a.type == 2 else a.f) for a in n.attribute]
        print(f"  {n.op_type:15s} in={len(n.input)} out={len(n.output)} "
              f"{('attrs=' + str(attrs)) if attrs else ''} {(n.name or '')[-45:]}")
    print(f"  taps: {[tt[-45:] for tt in tap_inputs]}")
