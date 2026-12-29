# -*- coding: utf-8 -*-
"""检查 memory 污染路径: int8 图中 cv2(Dequant 输出) -> enc_output.0(Quant 输入) 的全部节点。

row 79 (cv2) corr=0.95/eff=0.39 -> row 80 (enc_output.0) corr=0.12 断崖,
中间是 stages.0.1 + Transpose/Reshape/Where_1/Cast_3 等 fp32 算子段。
本脚本打印该段的完整节点结构、属性、外部输入。
"""
import json
from collections import deque
from pathlib import Path

import onnx

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"

mq = onnx.load(str(SRC))
g = mq.graph
prod, cons = {}, {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n
    for i in n.input:
        cons.setdefault(i, []).append(n)

START = "/backbone/backbone.0/projector/stages.0/stages.0.0/cv2/conv/Conv_output_0"
TAP80 = "/transformer/enc_output.0/Add_output_0"

# enc_output.0 链: Dequant <- Add <- MatMul <- Quant(X)
dq = prod[TAP80]
prev = prod[dq.input[0]]
if prev.op_type == "Add":
    calc = prod.get(prev.input[0]) or prod.get(prev.input[1])
else:
    calc = prev
q = prod[calc.input[0]]
END = q.input[0]
print(f"START = {START}")
print(f"END   = {END}   (enc_output.0 的 AscendQuant 输入, 即 memory)\n")

# 中游张量 = START 可达 ∩ END 祖先
down = {START}
d = deque([START])
while d:
    t = d.popleft()
    for n in cons.get(t, []):
        for o in n.output:
            if o and o not in down:
                down.add(o)
                d.append(o)
up = {END}
d = deque([END])
while d:
    t = d.popleft()
    n = prod.get(t)
    if n is None:
        continue
    for i in n.input:
        if i not in up:
            up.add(i)
            d.append(i)
mid = down & up
init_names = {i.name for i in g.initializer}
print(f"中游张量数: {len(mid)}\n")

print("=== 拓扑序节点 (cv2 输出 -> memory) ===")
ext_all = []
for n in g.node:
    if not any(o in mid for o in n.output):
        continue
    attrs = []
    for a in n.attribute:
        if a.type == onnx.AttributeProto.INT:
            attrs.append(f"{a.name}={a.i}")
        elif a.type == onnx.AttributeProto.FLOAT:
            attrs.append(f"{a.name}={a.f:g}")
        elif a.type == onnx.AttributeProto.INTS:
            attrs.append(f"{a.name}={list(a.ints)}")
        elif a.type == onnx.AttributeProto.TENSOR:
            attrs.append(f"{a.name}=tensor")
        elif a.type == onnx.AttributeProto.STRING:
            attrs.append(f"{a.name}={a.s!r}")
    ext_in = [i for i in n.input if i not in mid and i not in init_names]
    ext_all += ext_in
    print(f"[{n.op_type}] name={n.name}")
    print(f"  in : {list(n.input)}")
    print(f"  out: {list(n.output)}")
    if attrs:
        print(f"  attr: {attrs}")
    if ext_in:
        for e in ext_in:
            p = prod.get(e)
            print(f"  !! 外部输入 {e}  <-  {p.op_type if p else 'graph-input/init-elsewhere'} "
                  f"{p.name if p else ''}")
    print()

print(f"=== 全部外部输入汇总 ({len(set(ext_all))}) ===")
for e in sorted(set(ext_all)):
    p = prod.get(e)
    print(f"  {e}  <-  {p.op_type + ' ' + p.name if p else 'graph input / 初始化器以外'}")
