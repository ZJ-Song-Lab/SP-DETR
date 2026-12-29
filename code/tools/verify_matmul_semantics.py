# -*- coding: utf-8 -*-
"""MatMul 链 ideal rebuild 量纲验证 (row 0): 三假设对比确定 Add/Dequant 语义.

H1: tap = acc + bias        (Add 在 Dequant 前, 量化域)
H2: tap = acc*S + bias      (Add 数学在 Dequant 后)
H3: tap = (acc + bias)*S
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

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
brd = np.load(RUNS / "tap_board_fixed4_000011.npz")
x0 = np.load(RUNS / "dump_input_000011.npy")

r = 0
t = tmeta[r]
dq = qprod[t["tap"]]
prev = qprod[dq.input[0]]
mm = qprod[prev.input[0]] if prev.op_type == "Add" else prev
bias = qinit[prev.input[1]] if prev.op_type == "Add" else None
qn = qprod[mm.input[0]]
sa = next(a.f for a in qn.attribute if a.name == "scale")
offa = next((a.f for a in qn.attribute if a.name == "offset"), 0.0)
S = (np.asarray(qinit[dq.input[1]]).astype(np.uint64) & np.uint64(0xFFFFFFFF)) \
    .astype(np.uint32).view(np.float32).astype(np.float64)[0]
W = qinit[mm.input[1]].astype(np.float64)
print(f"row 0: sa={sa:.4f} offa={offa} S={S:.6g} W{W.shape} bias{bias.shape if bias is not None else None}")
B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64)
print(f"board tap: shape={B.shape} std={B.std():.3f} |max|={np.abs(B).max():.1f}")
print(f"bias: std={bias.std():.3f}")

# ---- 子图: Quant 输入的上游 (到 Dequant / 图输入) ----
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
tap_inputs = list(dict.fromkeys(tap_inputs))
extra_inputs = list(dict.fromkeys(extra_inputs))
for n in need_nodes:
    if n.op_type == "Reshape":
        del n.attribute[:]
order = {id(n): i for i, n in enumerate(gq.node)}
need_nodes = sorted(need_nodes, key=lambda n: order[id(n)])
print(f"子图: {len(need_nodes)} 节点, tap_in={len(tap_inputs)}, extra={len(extra_inputs)}")
print(f"  节点类型: {[n.op_type for n in need_nodes[:12]]}...")
inits = {i for n in need_nodes for i in n.input if i in qinit}
sub = helper.make_graph(
    need_nodes, "s",
    [helper.make_tensor_value_info(tt, onnx.TensorProto.FLOAT, None) for tt in tap_inputs + extra_inputs],
    [helper.make_tensor_value_info(XNAME, onnx.TensorProto.FLOAT, None)],
    [i for i in gq.initializer if i.name in inits])
msub = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
msub.ir_version = 8
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(msub.SerializeToString(), so, providers=["CPUExecutionProvider"])
tapidx = {tt["tap"]: i for i, tt in enumerate(tmeta)}
feeds = {tt: np.asarray(brd[f"out_{tapidx[tt]+2}"], dtype=np.float32) for tt in tap_inputs}
feeds.update({tt: x0 for tt in extra_inputs})
X = sess.run(None, feeds)[0].astype(np.float64)
print(f"X: shape={X.shape} std={X.std():.3f}")

# ---- ideal MatMul ----
q = np.clip(np.round(X * sa), -128, 127)
acc = q @ W   # (..., C_out)
print(f"acc: std={acc.std():.1f} |max|={np.abs(acc).max():.0f}")

for name, pred in (("H1 acc+bias", acc + bias),
                   ("H2 acc*S+bias", acc * S + bias),
                   ("H3 (acc+bias)*S", (acc + bias) * S),
                   ("H4 acc", acc)):
    a, b = pred.ravel(), B.ravel()
    cc = np.corrcoef(a, b)[0, 1]
    print(f"  {name:18s}: corr={cc:.6f} maxdiff={np.abs(a-b).max():.3f} "
          f"slope={np.median(b[np.abs(a)>1e-9]/a[np.abs(a)>1e-9]):.4f}")
