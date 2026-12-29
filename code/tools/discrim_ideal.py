# -*- coding: utf-8 -*-
"""判别: ideal-vs-fp32 的 0.97 corr 是 int8 量化噪声还是 rebuild bug?

A) 起点换成本地模拟 ideal int8 conv 输出 (x0 -> q -> conv -> *S):
   若 corr 仍 ~0.97 -> 量化噪声 (GN 链对 int8 输入敏感), rebuild 可信.
   若 corr > 0.999  -> rebuild 链有 bug, 需修.
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
probe = json.loads((RUNS / "probe_meta.json").read_text())["probe"]
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

# ---- 主干子图 (复用 compare_probe 的构建) ----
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
m = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
m.ir_version = 8
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])

# ---- row72 参数 (cv1/conv) ----
r72 = tmeta[72]
dq72 = qprod[r72["tap"]]
conv72 = qprod[dq72.input[0]]
qn72 = qprod[conv72.input[0]]
sa72 = next(a.f for a in qn72.attribute if a.name == "scale")
S72 = (qinit[dq72.input[1]].astype(np.uint64) & np.uint64(0xFFFFFFFF)) \
    .astype(np.uint32).view(np.float32).astype(np.float64)
W72 = qinit[conv72.input[1]].astype(np.float32)
print(f"row72 conv: W{W72.shape} sa={sa72:.4f} S per-ch={S72.shape} "
      f"S[:4]={np.round(S72[:4], 4)}")
print(f"conv72 pads/attrs: {[(a.name, list(a.ints)) for a in conv72.attribute]}")
print(f"qn72 input: {qn72.input[0][:60]}")

# ---- A: 本地 ideal int8 conv (输入 = fp32 图 Concat_output_0) ----
mfp1 = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp1 = mfp1.graph
cat_name = qn72.input[0]
hit = [n for n in gfp1.node if cat_name in n.output]
assert hit, cat_name
if cat_name not in {o.name for o in gfp1.output}:
    gfp1.output.append(helper.make_tensor_value_info(cat_name, onnx.TensorProto.FLOAT, None))
s1 = ort.InferenceSession(mfp1.SerializeToString(), so, providers=["CPUExecutionProvider"])
o1 = s1.run(None, {s1.get_inputs()[0].name: np.load(RUNS / "dump_input_000011.npy")})
v1 = {o.name: a for o, a in zip(s1.get_outputs(), o1)}
Xin = np.asarray(v1[cat_name], dtype=np.float64)
print(f"Conv 输入 ({cat_name[-40:]}): {Xin.shape} std={Xin.std():.3f}")

q = np.clip(np.round(Xin * sa72), -128, 127).astype(np.float32)
attrs = {a.name: (list(a.ints) if a.ints else a.i) for a in conv72.attribute}
cnv = helper.make_node("Conv", ["q", "w"], ["y"], **{
    k: v for k, v in attrs.items() if k in ("pads", "kernel_shape", "strides", "dilations", "group")})
cg = helper.make_graph([cnv], "c",
                       [helper.make_tensor_value_info("q", onnx.TensorProto.FLOAT, None)],
                       [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
                       [numpy_helper.from_array(W72, "w")])
cm = helper.make_model(cg, opset_imports=[onnx.helper.make_opsetid("", 11)])
cm.ir_version = 8
cs = ort.InferenceSession(cm.SerializeToString(), so, providers=["CPUExecutionProvider"])
acc = cs.run(None, {"q": q})[0].astype(np.float64)
X72_ideal = acc * S72[None, :, None, None]
print(f"ideal int8 conv 输出: {X72_ideal.shape} std={X72_ideal.std():.3f}")

outs = sess.run(None, {probe[0]: X72_ideal.astype(np.float32)})
idealA = {t: o for t, o in zip(probe[1:10], outs)}

# ---- 对比 fp32 ----
mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp = mfp.graph
existing = {o.name for o in gfp.output}
for nm in probe:
    for cand in (nm, nm.replace("/output_0", "")):
        hit = [n for n in gfp.node if cand in n.output]
        if hit:
            real = next(o for o in hit[0].output if o == cand)
            if real not in existing:
                gfp.output.append(helper.make_tensor_value_info(real, onnx.TensorProto.FLOAT, None))
                existing.add(real)
            break
s0 = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
o0 = s0.run(None, {s0.get_inputs()[0].name: np.load(RUNS / "dump_input_000011.npy")})
val = {o.name: arr for o, arr in zip(s0.get_outputs(), o0)}

print("\n== A) ideal-int8-conv 起点 vs fp32 全精度 ==")
for k, t in zip(range(1, 10), probe[1:10]):
    a = idealA[t].astype(np.float64)
    hit = None
    for cand in (t, t.replace("/output_0", "")):
        if cand in val:
            hit = cand
            break
    if hit is None:
        print(f"  {t[-55:]}: 无 fp32 匹配")
        continue
    b = np.asarray(val[hit], dtype=np.float64)
    cc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    print(f"  {t[-55:]}: corr={cc:.6f}")

# ---- B: 对照: board tap 起点 (重算, 与 sanity2 相同) ----
brd = np.load(RUNS / "tap_board_fixed4_000011.npz")
tap_idx = {t["tap"]: i for i, t in enumerate(tmeta)}
X72b = np.asarray(brd[f"out_{tap_idx[probe[0]]+2}"], dtype=np.float32)
outsB = sess.run(None, {probe[0]: X72b})
print("\n== B) board tap 起点与 A 的差 (board vs ideal-int8 conv) ==")
cc = np.corrcoef(X72b.astype(np.float64).ravel(), X72_ideal.ravel())[0, 1]
print(f"  起点本身: corr={cc:.6f} maxdiff={np.abs(X72b.astype(np.float64)-X72_ideal).max():.4f}")
