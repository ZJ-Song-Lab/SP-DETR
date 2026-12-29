# -*- coding: utf-8 -*-
"""验证 AscendQuant 溢出行为: saturate(clip) vs wrap-around.

row 73 (m.0/cv1, sa=32.29, 最烂) 输入 = Split(cv1 输出), 上游 board tap 可取.
q_sat = clip(round(X*sa), -128, 127)
q_wrap = ((round(X*sa)+128) mod 256) - 128
对比 R²(board, acc_* × S_f32) 哪个高.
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
    """从 board/fp32 tap 重建张量 tname 的值 (fp32 段子图)."""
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


def q_modes(X, sa, offa):
    xr = np.round(X.astype(np.float64) * sa) + offa
    q_sat = np.clip(xr, -128, 127)
    q_wrap = ((xr + 128.0) % 256.0) - 128.0
    return q_sat, q_wrap, xr


# ---- row 73: m.0/cv1 ----
r = 73
tap = meta[r]["tap"]
dq = qprod[tap]
conv = qprod[dq.input[0]]
qnode = qprod[conv.input[0]]
sa = next(a.f for a in qnode.attribute if a.name == "scale")
offa = next((a.f for a in qnode.attribute if a.name == "offset"), 0.0)
S = qinit[dq.input[1]]
S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
Wq = qinit[conv.input[1]].astype(np.float64)
b = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]
Xname = qnode.input[0]
print(f"===== row 73 m.0/cv1  sa={sa:.3f} offa={offa} 输入={Xname.split('/')[-1]} =====")
print(f"Wq.shape={Wq.shape}  S.shape={S.shape}  S_f32[:4]={S_f32[:4]}")

Xb = rebuild(Xname, "board")
Xf = rebuild(Xname, "fp32")
print(f"X_board: std={Xb.std():.3f} range [{Xb.min():.2f},{Xb.max():.2f}]")
print(f"X_fp32 : std={Xf.std():.3f} range [{Xf.min():.2f},{Xf.max():.2f}]")
ovf_b = (np.abs(Xb.astype(np.float64) * sa) > 127.5).mean()
ovf_f = (np.abs(Xf.astype(np.float64) * sa) > 127.5).mean()
print(f"|X*sa|>127.5 比例: board={ovf_b*100:.2f}%  fp32={ovf_f*100:.2f}%")

# 3x3 conv 手算 (pad=1, stride=1)
W = Wq[:, :, :, :]  # (128, 128, 3, 3)


def conv3x3(q, W):
    if q.ndim == 4:
        q = q[0]
    C_in, H, Wd = q.shape
    qp = np.pad(q, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros((W.shape[0], H, Wd), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            x = qp[:, i:i+H, j:j+Wd]  # (C_in,H,W)
            out += np.tensordot(W[:, :, i, j], x, axes=([1], [0]))
    return out


for mode, X in (("boardX", Xb), ("fp32X", Xf)):
    q_sat, q_wrap, xr = q_modes(X, sa, offa)
    acc_sat = conv3x3(q_sat, W)
    acc_wrap = conv3x3(q_wrap, W)
    sst = ((b - b.mean()) ** 2).sum()
    for tag, acc in (("sat", acc_sat), ("wrap", acc_wrap)):
        pred = acc * S_f32[:, None, None]
        r2 = 1 - ((b - pred) ** 2).sum() / sst
        pr = pred.ravel()
        m = np.abs(pr) > 1e-9
        slope = np.median(b.ravel()[m] / pr[m])
        print(f"  [{mode}] acc_{tag}: R²={r2:>9.5f} slope={slope:.4f}")
