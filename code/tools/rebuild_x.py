# -*- coding: utf-8 -*-
"""提取 tap->X 的 fp32 子图, 喂 board tap 值重建 X_board, 检验 cv1 链执行忠实性.

R²(cv1: board vs acc'*S/2^k) 高 -> 执行忠实, 差异全来自激活传导;
低 -> AscendQuant/Conv 执行非标准.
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
board = np.load(RUNS / "tap_board_fixed4_000011.npz")

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

XNAME = "/backbone/backbone.0/projector/Concat_output_0"

# 反向 BFS 收集闭包
need_nodes = []
seen = set()
stack = [XNAME]
tap_inputs = []
graph_input_names = {i.name for i in gq.input}
extra_inputs = []
while stack:
    nm = stack.pop()
    if nm in qinit:
        continue
    if nm in graph_input_names:
        extra_inputs.append(nm)
        continue
    p = qprod.get(nm)
    if p is None:
        continue
    if p.op_type == "AscendDequant":
        tap_inputs.append(nm)
        continue
    key = id(p)
    if key in seen:
        continue
    seen.add(key)
    need_nodes.append(p)
    stack.extend(p.input)

print(f"闭包: {len(need_nodes)} 节点, tap 输入 {len(tap_inputs)} 个, 图输入 {len(extra_inputs)}")

# 构造子图
inits_needed = set()
for n in need_nodes:
    for i in n.input:
        if i in qinit:
            inits_needed.add(i)
# 清洗: 删 opset11 不支持的属性 (Reshape.allowzero 等)
import copy
for n in need_nodes:
    if n.op_type == "Reshape":
        del n.attribute[:]
        # 保留 shape 输入, 无其它属性
sub = helper.make_graph(
    list(reversed(need_nodes)), "sub",
    [helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None)
     for t in tap_inputs + extra_inputs],
    [helper.make_tensor_value_info(XNAME, onnx.TensorProto.FLOAT, None)],
    [qinit_named for qinit_named in gq.initializer if qinit_named.name in inits_needed])
msub = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
msub.ir_version = 8
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(msub.SerializeToString(), so, providers=["CPUExecutionProvider"])

feeds = {}
for t in tap_inputs:
    idx = tap_idx.get(t)
    if idx is None or f"out_{idx+2}" not in board.files:
        raise SystemExit(f"tap 无 board 数据: {t}")
    feeds[t] = np.asarray(board[f"out_{idx+2}"], dtype=np.float32)
x0 = np.load(RUNS / "dump_input_000011.npy")
for t in extra_inputs:
    feeds[t] = x0
Xb = sess.run(None, feeds)[0]
print(f"X_board: {Xb.shape} range [{Xb.min():.4f}, {Xb.max():.4f}] std={Xb.std():.4f}")

# 对照 fp32 X
mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp = mfp.graph
fp_inits = {i.name: numpy_helper.to_array(i) for i in gfp.initializer}
fprod = {}
for n in gfp.node:
    for o in n.output:
        if o:
            fprod[o] = n
# fp32 图同名 X
fpX = fprod.get(XNAME)
xfp_name = fpX.input[0] if fpX is not None else None
# 用 tap_fp32 跑同一子图
fp = np.load(RUNS / "tap_fp32_000011_all.npz")
feeds_f = {t: np.asarray(fp[t], dtype=np.float32) for t in tap_inputs if t in fp.files}
feeds_f.update({t: x0 for t in extra_inputs})
Xf = sess.run(None, feeds_f)[0]
print(f"X_fp32 : {Xf.shape} range [{Xf.min():.4f}, {Xf.max():.4f}] std={Xf.std():.4f}")
cx = np.corrcoef(Xb.ravel(), Xf.ravel())[0, 1]
print(f"corr(X_board, X_fp32) = {cx:.5f}  std 比 = {Xb.std()/Xf.std():.4f}")

# ---- cv1 链: q' = round(Xb*sa); acc' = 1x1 conv; board ?= acc'*S/2^k ----
r = 72
tap = meta[r]["tap"]
dq = qprod[tap]
conv = qprod[dq.input[0]]
q = qprod[conv.input[0]]
sa = next(a.f for a in q.attribute if a.name == "scale")
S = qinit[dq.input[1]].astype(np.float64)
Wq = qinit[conv.input[1]].astype(np.float64)  # (256, 1536, 1, 1)
b = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]  # (256,H,W)

qp = np.clip(np.round(Xb[0].astype(np.float64) * sa), -128, 127)  # (C_in=1536?,H,W)
print(f"\nq' shape {qp.shape} (期望 C_in={Wq.shape[1]}), 饱和比例="
      f"{((np.abs(Xb.astype(np.float64)*sa) > 127.5)).mean()*100:.2f}%")
# 1x1 conv = tensordot
accp = np.tensordot(Wq[:, :, 0, 0], qp, axes=([1], [0]))  # (256, H, W)
a_old = np.load(RUNS / "faithful_acc_f4_000011.npz")
acco = np.asarray(a_old[tap], dtype=np.float64)[0]
print(f"corr(acc', acc_fp32模拟) = {np.corrcoef(accp.ravel(), acco.ravel())[0,1]:.5f}")
print(f"std(acc')/std(acc) = {accp.std()/acco.std():.4f}")

print(f"\n{'k':>3} {'R²_new(acc_from_boardX)':>14} {'slope':>8} {'R²_old(acc_fp32X)':>16}")
sst = ((b - b.mean()) ** 2).sum()
for k in range(37, 42):
    predn = accp * S[:, None, None] / 2.0 ** k
    predo = acco * S[:, None, None] / 2.0 ** k
    r2n = 1 - ((b - predn) ** 2).sum() / sst
    r2o = 1 - ((b - predo) ** 2).sum() / sst
    pr = predn.ravel()
    m = np.abs(pr) > 1e-6
    slope = np.median(b.ravel()[m] / pr[m])
    print(f"{k:>3} {r2n:>14.5f} {slope:>8.4f} {r2o:>16.5f}")
