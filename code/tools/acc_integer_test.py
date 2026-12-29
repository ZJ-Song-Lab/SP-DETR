# -*- coding: utf-8 -*-
"""决定性检验: board = acc_int * S_f32 (整数累加器).
1) board/S_f32 的整数性 -> 判定反量化公式
2) diff = acc_ideal - acc_board 是 65536/32768/256/128 的倍数比例 -> 判定累加器位宽溢出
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


def conv3x3(q, W):
    if q.ndim == 4:
        q = q[0]
    C_in, H, Wd = q.shape
    qp = np.pad(q, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros((W.shape[0], H, Wd), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            x = qp[:, i:i+H, j:j+Wd]
            out += np.tensordot(W[:, :, i, j], x, axes=([1], [0]))
    return out


def analyze(r, tag):
    tap = meta[r]["tap"]
    dq = qprod[tap]
    conv = qprod[dq.input[0]]
    qnode = qprod[conv.input[0]]
    sa = next(a.f for a in qnode.attribute if a.name == "scale")
    offa = next((a.f for a in qnode.attribute if a.name == "offset"), 0.0)
    S = qinit[dq.input[1]]
    S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
    W = qinit[conv.input[1]].astype(np.float64)
    k = W.shape[2]
    B = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]

    Xb = rebuild(qnode.input[0], "board")
    q = np.round(Xb.astype(np.float64) * sa) + offa
    q = np.clip(q, -128, 127)
    if q.ndim == 4:
        q = q[0]
    if k == 1:
        acc = np.einsum("ihw,oi->ohw", q, W[:, :, 0, 0])
    else:
        acc = conv3x3(q, W)
    print(f"\n===== row {r} {tag}  k={k}x{k}  sa={sa:.3f} =====")
    print(f"acc_ideal: std={acc.std():.0f} range [{acc.min():.0f},{acc.max():.0f}]  "
          f"|acc|>32767: {(np.abs(acc)>32767).mean()*100:.2f}%  "
          f"|acc|>127: {(np.abs(acc)>127).mean()*100:.2f}%")

    # 1) 整数性: board/S_f32
    accB = B / S_f32[:, None, None]
    fr = np.abs(accB - np.round(accB))
    print(f"board/S 整数性: |frac|<0.05 比例 = {(fr<0.05).mean()*100:.1f}%  "
          f"frac p50={np.percentile(fr,50):.4f} p90={np.percentile(fr,90):.4f}")
    accBi = np.round(accB)
    print(f"acc_board: std={accBi.std():.0f} range [{accBi.min():.0f},{accBi.max():.0f}]")
    d = acc - accBi
    cc = np.corrcoef(acc.ravel(), accBi.ravel())[0, 1] if accBi.std() > 0 else float("nan")
    print(f"corr(acc_ideal, acc_board) = {cc:.4f}   diff range [{d.min():.0f},{d.max():.0f}]")
    for modname, mval in (("65536", 65536), ("32768", 32768), ("256", 256), ("128", 128)):
        dm = d / mval
        ism = np.abs(dm - np.round(dm)) < 0.05
        print(f"  diff % {modname} (容差5%): {ism.mean()*100:6.2f}%")
    return acc, accBi


analyze(72, "projector cv1 (正常)")
analyze(73, "m.0/cv1 (崩)")
