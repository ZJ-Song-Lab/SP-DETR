# -*- coding: utf-8 -*-
"""复核: tapall dump 的 row73 (m.0/cv1 Dequant 输出) vs probe ideal conv B_m0.

上窗口判定 row73 "崩" (M 满秩高斯样), 但当时 Xin rebuild 可能用了错误的
4-way Split 语义 (实际 2-way [128,128]). probe 已证 Split_1/m.0 链忠实,
这里直接对比 board tap (tapall out_75) 与 ideal conv 输出 (B_m0).
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
meta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
tap_idx = {t["tap"]: i for i, t in enumerate(meta)}

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

print("rows 72-79 链:")
for r in range(72, 80):
    print(f"  row {r}: {meta[r]['tap'][-65:]}  op={meta[r]['op']}")

# ---- 主干子图 (理想 Split_1) ----
probe = json.loads((RUNS / "probe_meta.json").read_text())["probe"]
seen, stack = set(), list(probe[1:10])
need_nodes, node_ids, tap_inputs = [], set(), []
gin = {i.name for i in gq.input}
while stack:
    nm = stack.pop()
    if nm in qinit or nm in seen:
        continue
    seen.add(nm)
    if nm in gin:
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
inits = {i for n in need_nodes for i in n.input if i in qinit}
sub = helper.make_graph(
    need_nodes, "s",
    [helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None) for t in tap_inputs],
    [helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None) for t in probe[1:10]],
    [i for i in gq.initializer if i.name in inits])
mm = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
mm.ir_version = 8
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(mm.SerializeToString(), so, providers=["CPUExecutionProvider"])

brd = np.load(RUNS / "tap_board_fixed4_000011.npz")
X72 = np.asarray(brd[f"out_{tap_idx[probe[0]]+2}"], dtype=np.float32)
outs = sess.run(None, {probe[0]: X72})
ideal = {t: o for t, o in zip(probe[1:10], outs)}
Split1_ideal = ideal[probe[9]]     # (1,128,32,32)

# ---- m.0.cv1 ideal conv ----
r73 = meta[73]
dq73 = qprod[r73["tap"]]
conv73 = qprod[dq73.input[0]]
qn73 = qprod[conv73.input[0]]
sa73 = next(a.f for a in qn73.attribute if a.name == "scale")
S73 = (qinit[dq73.input[1]].astype(np.uint64) & np.uint64(0xFFFFFFFF)) \
    .astype(np.uint32).view(np.float32).astype(np.float64)
W73 = qinit[conv73.input[1]].astype(np.float32)
q = np.clip(np.round(Split1_ideal.astype(np.float64) * sa73), -128, 127).astype(np.float32)
attrs = {a.name: (list(a.ints) if a.ints else a.i) for a in conv73.attribute}
cnv = helper.make_node("Conv", ["q", "w"], ["y"], **{
    k: v for k, v in attrs.items() if k in ("pads", "kernel_shape", "strides", "dilations", "group")})
cg = helper.make_graph([cnv], "c",
                       [helper.make_tensor_value_info("q", onnx.TensorProto.FLOAT, None)],
                       [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
                       [numpy_helper.from_array(W73, "w")])
cm = helper.make_model(cg, opset_imports=[onnx.helper.make_opsetid("", 11)])
cm.ir_version = 8
cs = ort.InferenceSession(cm.SerializeToString(), so, providers=["CPUExecutionProvider"])
acc = cs.run(None, {"q": q})[0].astype(np.float64)
B_m0 = acc * S73[None, :, None, None]

# ---- 对比 tapall row73 board dump ----
B = np.asarray(brd[f"out_{tap_idx[r73['tap']]+2}"], dtype=np.float64)
a = B_m0.ravel()
cc = np.corrcoef(a, B.ravel())[0, 1]
m = np.abs(a) > 1e-9
print(f"\nrow73 (m.0/cv1 Dequant 输出) board vs ideal(int8 conv):")
print(f"  corr={cc:.6f} maxdiff={np.abs(a-B.ravel()).max():.4f} "
      f"slope={np.median(B.ravel()[m]/a[m]):.4f}")
print(f"  ideal: {B_m0.shape} std={B_m0.std():.3f}")
print(f"  board: {B.shape} std={B.std():.3f}")

# 上窗口 "std=5.437" 的来源复现: 用 4-way Split 语义错误 rebuild 的 Xin?
# (仅打印 shape 供对照, 不重跑错误版本)
print(f"\nSplit_1_ideal shape={Split1_ideal.shape} std={Split1_ideal.std():.3f}")
