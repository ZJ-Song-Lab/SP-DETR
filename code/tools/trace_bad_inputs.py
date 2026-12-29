# -*- coding: utf-8 -*-
"""直接打印崩坏链上游节点结构 (Dequant -> ... -> Quant -> 输入来源)。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"

TARGETS = [
    "/transformer/enc_output.0/Add_output_0",
    "/transformer/enc_out_bbox_embed.0/layers.0/Add_output_0",
    "/transformer/decoder/ref_point_head/layers.0/Add_output_0",
    "/transformer/decoder/layers.0/self_attn/Add_output_0",
    "/transformer/decoder/layers.0/self_attn/Add_1_output_0",
    "/transformer/decoder/layers.0/cross_attn/attention_weights/Add_output_0",
]

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n
ginput = {i.name for i in g.input}


def desc(cur, depth):
    """递归打印上游链, 最多 depth 层。"""
    if cur in inits:
        a = numpy_helper.to_array(inits[cur])
        print(f"{'  ' * depth}INIT {cur.split('/')[-1]} {a.shape} "
              f"range[{a.min():.3f},{a.max():.3f}]")
        return
    if cur in ginput:
        print(f"{'  ' * depth}GRAPH_INPUT {cur}")
        return
    n = prod.get(cur)
    if n is None:
        print(f"{'  ' * depth}?? 无生产者: {cur}")
        return
    ins = ",".join(i.split("/")[-1][:28] for i in n.input)
    print(f"{'  ' * depth}{n.op_type} [{n.name.split('/')[-1] if n.name else cur}] "
          f"({ins}) -> {cur.split('/')[-1]}")
    if depth < 5:
        for i in n.input[:2]:
            desc(i, depth + 1)


for t in TARGETS:
    dq = prod.get(t)
    print("=" * 96)
    print(f"[{t}]  生产者: {dq.op_type if dq else '??'}")
    if dq is None:
        continue
    desc(dq.input[0], 1)
