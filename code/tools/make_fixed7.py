# -*- coding: utf-8 -*-
"""fixed7 = fixed4 + stages.0.0/Split 替换为 2 个独立 Slice 节点.

依据: 崩链唯一共性是吃 Split/Concat 输出; 拓扑显示 C2f 串行结构,
row 73 (m.0.cv1) 是唯一直接吃 Split 输出的量化链, row 79 的崩是污染
经 m 链 + s1 直通 Concat 的下游传播. fixed6 (fp32 化 73/79) 无效说明
数据在 buffer 里就已错 (Split 写出 bug) 或通用读通路 bug -> 必须换掉
Split 内核本身.

手术: Split(axis=1, split=[128,128], 2 outputs)
   -> Slice_0(starts=[0], ends=[128], axes=[1]) -> Split_output_0
   -> Slice_1(starts=[128], ends=[256], axes=[1]) -> Split_output_1
其余全部不动 (保留 fixed4 量化形态).
"""
import numpy as np
import onnx
from onnx import helper, numpy_helper

RUNS = __import__("pathlib").Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"
OUT = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed7.onnx"

m = onnx.load(str(SRC))
g = m.graph

splits = [n for n in g.node if n.op_type == "Split" and "stages.0.0" in (n.name or "")]
assert len(splits) == 1, [n.name for n in splits]
sp = splits[0]
attrs = {a.name: onnx.helper.get_attribute_value(a) for a in sp.attribute}
axis = attrs["axis"]
parts = list(attrs["split"])
print(f"Split: {sp.name}")
print(f"  input={sp.input[0][-60:]}")
print(f"  axis={axis} split={parts} outputs={len(sp.output)}")
assert len(parts) == 2 and sum(parts) == 256, parts

src = sp.input[0]
outs = list(sp.output)
idx = list(g.node).index(sp)
g.node.remove(sp)

off = 0
for k, (o, ln) in enumerate(zip(outs, parts)):
    p = f"splitfix{k}"
    g.initializer.extend([
        numpy_helper.from_array(np.array([off], dtype=np.int64), f"{p}_starts"),
        numpy_helper.from_array(np.array([off + ln], dtype=np.int64), f"{p}_ends"),
        numpy_helper.from_array(np.array([axis], dtype=np.int64), f"{p}_axes"),
    ])
    g.node.insert(idx + k, helper.make_node(
        "Slice", [src, f"{p}_starts", f"{p}_ends", f"{p}_axes"], [o],
        name=f"{sp.name}_slicefix_{k}"))
    print(f"  Slice_{k}: [{off}:{off+ln}] axis={axis} -> {o[-45:]}")
    off += ln

onnx.save(m, str(OUT))

# ---- 结构 sanity: 图仍连通, 无悬空输入 ----
m2 = onnx.load(str(OUT))
g2 = m2.graph
init_names = {i.name for i in g2.initializer}
in_names = {i.name for i in g2.input}
dangling = []
for n in g2.node:
    for i in n.input:
        if i and i not in init_names and i not in in_names:
            if not any(i in (o for n2 in g2.node for o in n2.output) for n2 in g2.node):
                dangling.append((n.op_type, i))
print(f"\nsaved {OUT.name}: nodes={len(g2.node)} inits={len(g2.initializer)}")
print(f"悬空输入: {len(dangling)}")
assert not dangling
print("OK")
