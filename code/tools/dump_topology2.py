# -*- coding: utf-8 -*-
"""精确 dump: rows 72-79 每条链的 Xin 来源链 + Split 各输出消费者 + Concat 各输入来源."""
import json
from pathlib import Path

import numpy as np
import onnx

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
tap_names = {t["tap"] for t in meta}

m = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
g = m.graph
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n


def chain_of(tname, depth=8):
    out = []
    cur = tname
    for _ in range(depth):
        p = prod.get(cur)
        if p is None:
            out.append(f"[init/input] {cur[-50:]}")
            break
        tag = "TAP" if cur in tap_names else ""
        out.append(f"{p.op_type}{tag}({(p.name or '')[-45:]}) -> {cur[-45:]}")
        cur = p.input[0] if p.input else None
        if cur is None:
            break
    return out


print("========= rows 72-79 量化链 Xin 来源 =========")
for r in range(72, 80):
    tap = meta[r]["tap"]
    dq = prod[tap]
    conv = prod[dq.input[0]]
    q = prod[conv.input[0]]
    xin = q.input[0]
    print(f"\n--- row {r}: {tap.split('stages.0/')[-1] if 'stages' in tap else tap[-50:]}")
    print(f"  conv: {(conv.name or '')[-60:]}  k={dict((a.name, onnx.helper.get_attribute_value(a)) for a in conv.attribute if a.name=='kernel_shape')}")
    print(f"  Xin: {xin[-70:]}")
    for line in chain_of(xin, 6):
        print(f"    {line}")

# Split 节点
print("\n========= Split 节点 =========")
for n in g.node:
    if n.op_type == "Split" and "stages.0.0" in (n.name or ""):
        print(f"节点: {n.name}")
        print(f"  inputs: {list(n.input)}")
        print(f"  outputs: {list(n.output)}")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        print(f"  attrs: {attrs}")
        for o in n.output:
            cons = [f"{c.op_type}({(c.name or '')[-40:]})" for c in g.node if o in c.input]
            print(f"  {o[-45:]} -> 消费者: {cons}")

# Concat 节点
print("\n========= Concat 节点 (stages.0.0) =========")
for n in g.node:
    if n.op_type == "Concat" and "stages.0.0" in (n.name or ""):
        print(f"节点: {n.name}")
        for i in n.input:
            p = prod.get(i)
            pn = f"{p.op_type}({(p.name or '')[-45:]})" if p is not None else "[init]"
            tap_tag = " [TAP]" if i in tap_names else ""
            print(f"  输入 {i[-50:]}{tap_tag} <- {pn}")
        cons = [f"{c.op_type}({(c.name or '')[-40:]})" for c in g.node if n.output[0] in c.input]
        print(f"  输出 -> 消费者: {cons}")
