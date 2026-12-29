# -*- coding: utf-8 -*-
"""验证 stages.0.1 LN 分解 N=32 bug (应为 256) 并生成 fixed3 全图。

证据: int8 图 stages.0.1/LayerNormalization_N = 32.0, 但该 LN 对
(1,32,32,256) NHWC 的 axes=[3] (256 通道) 归一化 -> N 应为 256.
mean/var 被放大 256/32=8 倍 -> memory 缩放 ~0.1x + 偏移, 毁掉全部 transformer.

验证: 子图把 N 改 256 后, fp32 真值 Y79 -> 输出应 corr~=1 匹配 X_true.
"""
import copy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
START = "/backbone/backbone.0/projector/stages.0/stages.0.0/cv2/conv/Conv_output_0"
END = "/transformer/Where_1_output_0"
NNAME = "/backbone/backbone.0/projector/stages.0/stages.0.1/LayerNormalization_N"

mq = onnx.load(str(SRC))
g = mq.graph
iq = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod, cons = {}, {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n
    for i in n.input:
        cons.setdefault(i, []).append(n)

print("[1] stages.0.1 LN 归一化维度证据")
w = iq["backbone.0.projector.stages.0.1.weight"]
b_ = iq["backbone.0.projector.stages.0.1.bias"]
print(f"  stages.0.1.weight shape={w.shape}  bias shape={b_.shape}")
print(f"  当前 N = {np.ravel(iq[NNAME]).tolist()}")
mfp = onnx.load(str(FP32))
gfp = mfp.graph
for n in gfp.node:
    if n.op_type == "LayerNormalization" and "stages.0.1" in n.name:
        ax = next((a.i for a in n.attribute if a.name == "axis"), None)
        ep = next((a.f for a in n.attribute if a.name == "epsilon"), None)
        win = [i for i in n.input if i in {t.name for t in gfp.initializer}]
        wshape = None
        for i in win:
            arr = numpy_helper.to_array(next(t for t in gfp.initializer if t.name == i))
            if arr.size == w.size:
                wshape = arr.shape
        print(f"  fp32 原生 LN: name={n.name} axis={ax} eps={ep} weight_shape={wshape}")

# ---------- 2. 子图构造 (复用 subgraph_check 逻辑) ----------
down = {START}
queue = [START]
while queue:
    t = queue.pop()
    for n in cons.get(t, []):
        for o in n.output:
            if o and o not in down:
                down.add(o)
                queue.append(o)
up = {END}
queue = [END]
while queue:
    t = queue.pop()
    n = prod.get(t)
    if n is None:
        continue
    for i in n.input:
        if i not in up:
            up.add(i)
            queue.append(i)
mid = down & up
sub_nodes = []
for n in g.node:
    if n.op_type == "AscendDequant" or not any(o in mid for o in n.output):
        continue
    nn = copy.deepcopy(n)
    if nn.op_type == "Reshape":
        for a in list(nn.attribute):
            if a.name == "allowzero":
                nn.attribute.remove(a)
    sub_nodes.append(nn)

need_init = set()
for n in sub_nodes:
    for i in n.input:
        if any(i == t.name for t in g.initializer):
            need_init.add(i)
ext_dyn = []
sub_outs = {o for m in sub_nodes for o in m.output}
for n in sub_nodes:
    for i in n.input:
        if i != START and i not in need_init and i not in sub_outs:
            ext_dyn.append(i)
ext_dyn = sorted(set(ext_dyn))


def build_sub(n_value):
    sg = onnx.GraphProto()
    sg.name = "memory_path_sub"
    for t in g.initializer:
        if t.name in need_init:
            if t.name == NNAME and n_value is not None:
                sg.initializer.append(numpy_helper.from_array(
                    np.array([n_value], dtype=np.float32), NNAME))
            else:
                sg.initializer.append(t)
    for n in sub_nodes:
        sg.node.append(n)
    sg.input.append(helper.make_tensor_value_info(START, onnx.TensorProto.FLOAT, None))
    for e in ext_dyn:
        sg.input.append(helper.make_tensor_value_info(e, onnx.TensorProto.FLOAT, None))
    sg.output.append(helper.make_tensor_value_info(END, onnx.TensorProto.FLOAT, None))
    ms = onnx.ModelProto()
    ms.ir_version = mq.ir_version
    ms.opset_import.extend(mq.opset_import)
    ms.graph.CopyFrom(sg)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(ms.SerializeToString(), so, providers=["CPUExecutionProvider"])


sess_bad = build_sub(None)
sess_fix = build_sub(256.0)

# ---------- 3. fp32 前向取 X_true; 板上/fp32 的 Y79 ----------
gfp2 = mfp.graph
fp_outs = {o for n in gfp2.node for o in n.output if o}
for i in range(len(gfp2.value_info) - 1, -1, -1):
    if gfp2.value_info[i].name == END:
        del gfp2.value_info[i]
gfp2.output.append(helper.make_tensor_value_info(END, onnx.TensorProto.FLOAT, None))
so2 = ort.SessionOptions()
so2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sfp = ort.InferenceSession(mfp.SerializeToString(), so2, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = sfp.run(None, {sfp.get_inputs()[0].name: x0})
X_true = np.asarray(outs[-1], dtype=np.float64)

board = np.load(RUNS / "tap_board_all_000011.npz")
fpv = np.load(RUNS / "tap_fp32_000011_all.npz")
b79 = np.asarray(board["out_81"], dtype=np.float64)
Y79 = np.asarray(fpv[START], dtype=np.float64)


def stat(tag, pred):
    p = pred.ravel()
    t = X_true.ravel()
    c = float(np.corrcoef(p, t)[0, 1])
    A = np.stack([t, np.ones_like(t)], 1)
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    rel = float(np.abs(p - t).mean() / (np.abs(t).mean() + 1e-9))
    print(f"  {tag:<26} corr={c:+.4f}  fit=pred~{coef[0]:+.4f}*X{coef[1]:+.4f}  relerr={rel:.3f}")


sub_in = [i.name for i in sess_bad.get_inputs()]


def run(s, a):
    return np.asarray(s.run(None, {n: a.astype(np.float32) for n in sub_in})[0], dtype=np.float64)


print("\n[2] N 修复验证 (输出 vs X_true)")
stat("Y79 N=32(现状)", run(sess_bad, Y79))
stat("Y79 N=256(修复)", run(sess_fix, Y79))
stat("b79 N=32(现状)", run(sess_bad, b79))
stat("b79 N=256(修复)", run(sess_fix, b79))

# ---------- 4. 生成 fixed3 全图 ----------
if float(np.corrcoef(run(sess_fix, Y79).ravel(), X_true.ravel())[0, 1]) > 0.99:
    m3 = onnx.load(str(SRC))
    hit = 0
    new_init = []
    for t in m3.graph.initializer:
        if t.name == NNAME:
            new_init.append(numpy_helper.from_array(np.array([256.0], dtype=np.float32), NNAME))
            hit += 1
        else:
            new_init.append(t)
    del m3.graph.initializer[:]
    m3.graph.initializer.extend(new_init)
    out = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed3.onnx"
    onnx.save(m3, str(out))
    print(f"\n[3] 修复确认 -> 已保存 {out.name} (替换 {hit} 个 initializer: N 32->256)")
else:
    print("\n[3] N=256 未完全恢复, 需进一步排查 (不生成 fixed3)")
