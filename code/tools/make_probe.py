# -*- coding: utf-8 -*-
"""probe 图: fixed4 + cv1/bn→act→Split→m.0.cv1 路径全部中间张量加为图输出.

上板 dump 后与本地 rebuild 理想值逐步对比, 定位错排发生的第一个节点.
probe 输出顺序 (dump npz 的 out_2 起):
  0. row72 tap (cv1/conv Dequant 输出, 自校验)
  1..n. LayerNorm 展开 -> Transpose_1 -> act/Mul (主干拓扑序)
  n+1, n+2. Split_output_0/1
  n+3. m.0/cv1/bn/Transpose_1_output_0
  n+4. m.0/cv1/act/Mul_output_0
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"
OUT = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4-probe.onnx"

m = onnx.load(str(SRC))
g = m.graph
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

# ---- Split 上游主干 (到 Dequant tap) ----
sp = [n for n in g.node if n.op_type == "Split" and "stages.0.0" in (n.name or "")][0]
upstream = []
cur = sp.input[0]
while True:
    p = prod.get(cur)
    if p is None or p.op_type == "AscendDequant":
        break
    upstream.append((p, cur))
    cur = p.input[0]
print(f"上游主干终点 (应为 row72 tap): {cur[-70:]}")

probe_outs = [cur]
for node, oname in upstream[::-1]:
    probe_outs.append(oname)
    print(f"  + {node.op_type:22s} {oname[-60:]}")

for i, o in enumerate(sp.output):
    probe_outs.append(o)
    print(f"  + Split_output_{i}")

# ---- m.0.cv1 下游两个探针 ----
for suffix in ("m.0/cv1/bn/Transpose_1", "m.0/cv1/act/Mul"):
    nodes = [n for n in g.node if (n.name or "").endswith(suffix)]
    assert len(nodes) == 1, (suffix, len(nodes))
    probe_outs.append(nodes[0].output[0])
    print(f"  + {suffix.split('/')[-2:]} -> {nodes[0].output[0][-50:]}")

existing = {o.name for o in g.output}
for nm in probe_outs:
    if nm not in existing:
        g.output.append(helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
onnx.save(m, str(OUT))
print(f"\nsaved {OUT.name}: graph outputs={len(g.output)} (probe 新增 {len(probe_outs)})")

meta = dict(probe=probe_outs, base_tap=cur)
(RUNS / "probe_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print("saved probe_meta.json")
