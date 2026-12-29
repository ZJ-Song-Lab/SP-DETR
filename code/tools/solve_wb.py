# -*- coding: utf-8 -*-
"""反解 row 73 板上实际权重 Wq_board:
acc_board[o] = im2col(q)^T @ Wq_board[o]  (1024 方程, 1152 未知, ridge 向 Wq 收缩)
对比 Wq_board vs Wq: 缩放/右移/错排?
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
fp = np.load(RUNS / "tap_fp32_000011_all.npz")

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n


def rebuild(tname, feed_mode):
    need_nodes, seen, stack = [], set(), [tname]
    tap_inputs, extra_inputs = [], []
    gin = {i.name for i in gq.input}
    while stack:
        nm = stack.pop()
        if nm in qinit:
            continue
        if nm in gin:
            extra_inputs.append(nm)
            continue
        p = qprod.get(nm)
        if p is None:
            continue
        if p.op_type == "AscendDequant":
            tap_inputs.append(nm)
            continue
        if id(p) in seen:
            continue
        seen.add(id(p))
        need_nodes.append(p)
        stack.extend(p.input)
    for n in need_nodes:
        if n.op_type == "Reshape":
            del n.attribute[:]
    inits = {i for n in need_nodes for i in n.input if i in qinit}
    sub = helper.make_graph(
        list(reversed(need_nodes)), "s",
        [helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None)
         for t in tap_inputs + extra_inputs],
        [helper.make_tensor_value_info(tname, onnx.TensorProto.FLOAT, None)],
        [i for i in gq.initializer if i.name in inits])
    m = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
    m.ir_version = 8
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    src = board if feed_mode == "board" else fp
    feeds = {}
    for t in tap_inputs:
        idx = tap_idx.get(t)
        feeds[t] = np.asarray(src[f"out_{idx+2}" if feed_mode == "board" else t],
                              dtype=np.float32)
    x0 = np.load(RUNS / "dump_input_000011.npy")
    feeds.update({t: x0 for t in extra_inputs})
    return sess.run(None, feeds)[0]


r = 73
tap = meta[r]["tap"]
dq = qprod[tap]
conv = qprod[dq.input[0]]
qnode = qprod[conv.input[0]]
sa = next(a.f for a in qnode.attribute if a.name == "scale")
S = qinit[dq.input[1]]
S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
Wq = qinit[conv.input[1]].astype(np.float64)  # (128,128,3,3)
O, I = Wq.shape[0], Wq.shape[1]
B = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]  # (128,32,32)
accB = B / S_f32[:, None, None]  # 反量化到 acc 域

Xb = rebuild(qnode.input[0], "board")
q = np.clip(np.round(Xb.astype(np.float64) * sa), -128, 127)
if q.ndim == 4:
    q = q[0]
H = W_ = 32
qp = np.pad(q, ((0, 0), (1, 1), (1, 1)))  # (128,34,34)

# im2col: X_mat (1024, 1152), 列序 (i,ki,kj)
cols = []
for i in range(I):
    for ki in range(3):
        for kj in range(3):
            patch = qp[i, ki:ki+H, kj:kj+W_]  # (32,32)
            cols.append(patch.ravel())
X_mat = np.stack(cols, axis=1)  # (1024, 1152)
print(f"X_mat: {X_mat.shape}  accB: {accB.shape}")

# ridge 反解: w_o = (X^T X + a I)^-1 (X^T y_o + a * Wq_o)
G = X_mat.T @ X_mat
alpha = 1.0 * np.trace(G) / G.shape[0]  # 平均能量级正则
A = G + alpha * np.eye(G.shape[0])
Xty = X_mat.T @ accB.reshape(O, -1).T  # (1152, O)
Wq_flat = Wq.reshape(O, -1)  # (O, 1152) 列序 (i,ki,kj) 与 X_mat 一致
rhs = Xty + alpha * Wq_flat.T
Wb = np.linalg.solve(A, rhs).T  # (O, 1152)

# 拟合质量
pred = (X_mat @ Wb.T).T.reshape(O, H, W_)
cc = np.corrcoef(pred.ravel(), accB.ravel())[0, 1]
print(f"ridge 拟合: corr(Wb conv, accB) = {cc:.5f}  alpha={alpha:.1f}")

# 结构分析
ratios = []
for o in range(O):
    m = np.abs(Wq_flat[o]) > 2
    if m.sum() > 10:
        ratios.append(np.median(Wb[o][m] / Wq_flat[o][m]))
ratios = np.array(ratios)
print(f"\nWb/Wq 逐通道中位: p10={np.percentile(ratios,10):.4f} p50={np.percentile(ratios,50):.4f} "
      f"p90={np.percentile(ratios,90):.4f}")
print(f"|Wb| max={np.abs(Wb).max():.1f}  |Wq| max={np.abs(Wq_flat).max():.0f}")

# Wb 与 k_c 一致性: k_c[o] 应 = median(Wb[o]/Wq[o])
# 每通道内 Wb/Wq 的分散 (若纯缩放应集中)
intra = []
for o in range(O):
    m = np.abs(Wq_flat[o]) > 2
    if m.sum() > 10:
        rr = Wb[o][m] / Wq_flat[o][m]
        intra.append(np.percentile(rr, 90) / np.percentile(rr, 10))
intra = np.array(intra)
print(f"通道内 Wb/Wq p90/p10: med={np.median(intra):.3f} (纯缩放应≈1)")

# kernel 位置结构: Wb[o,i,ki,kj] / Wq[o,i,ki,kj] 按 (ki,kj) 位置的中位
print("\n按 kernel 位置的 Wb/Wq 中位 (9 宫格):")
for ki in range(3):
    row = []
    for kj in range(3):
        idx = [i * 9 + ki * 3 + kj for i in range(I)]
        vals = []
        for o in range(0, O, 8):
            wq = Wq_flat[o][idx]
            wb = Wb[o][idx]
            m = np.abs(wq) > 2
            if m.sum() > 3:
                vals.append(np.median(wb[m] / wq[m]))
        row.append(f"{np.median(vals):+.3f}")
    print("   " + "  ".join(row))

# round(Wb) 是否 int8 整数
print(f"\nWb 整数性: |frac|<0.25 比例 = {(np.abs(Wb-np.round(Wb))<0.25).mean()*100:.1f}%")
np.savez(RUNS / "row73_wb_solve.npz", Wb=Wb.reshape(O, I, 3, 3), Wq=Wq, accB=accB, q=q)
print("saved row73_wb_solve.npz")
