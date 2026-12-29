# -*- coding: utf-8 -*-
"""Gemm 链对比 v2: 修正 transB=0 (Y = X @ W), 加 bias, 多种组合试探."""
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
gin = {i.name for i in gq.input}

brd = np.load(RUNS / "tap_board_fixed4_000011.npz")
x0 = np.load(RUNS / "dump_input_000011.npy")


def rebuild(tname):
    need_nodes, seen, stack = [], set(), [tname]
    tap_inputs, extra_inputs = [], []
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
    feeds = {t: np.asarray(brd[f"out_{tap_idx[t]+2}"], dtype=np.float32) for t in tap_inputs}
    feeds.update({t: x0 for t in extra_inputs})
    return sess.run(None, feeds)[0].astype(np.float64)


def report(tag, a, b):
    cc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    m = np.abs(a.ravel()) > 1e-9
    sl = np.median(b.ravel()[m] / a.ravel()[m]) if m.any() else float("nan")
    print(f"    {tag:28s} corr={cc:+.4f} slope={sl:+.4f}")
    return cc


for r in (88, 98):
    tap = meta[r]["tap"]
    dq = qprod[tap]
    gemm = qprod[dq.input[0]]
    qn = qprod[gemm.input[0]]
    sa = next(a.f for a in qn.attribute if a.name == "scale")
    S = qinit[dq.input[1]]
    S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
    W = qinit[gemm.input[1]].astype(np.float64)
    C = qinit[gemm.input[2]].astype(np.float64) if len(gemm.input) >= 3 and gemm.input[2] in qinit else None
    B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64)
    if B.ndim == 3:
        B = B[0]

    X = rebuild(qn.input[0])
    q = np.clip(np.round(X * sa), -128, 127)
    print(f"=== row {r}: {tap.split('decoder/')[-1]}")
    print(f"  W {W.shape} |max|={np.abs(W).max():.0f}  C {C.shape if C is not None else None} "
          f"{C.dtype if C is not None else ''} |max|={np.abs(C).max() if C is not None else 0:.1f}  "
          f"S_f32 {S_f32.shape} [{S_f32.min():.3e},{S_f32.max():.3e}]")
    print(f"  X {X.shape} [{X.min():.2f},{X.max():.2f}] std={X.std():.3f}; "
          f"B {B.shape} std={B.std():.4f}")

    y = q @ W                       # transB=0
    report("q@W *S", (y) * S_f32, B)
    if C is not None:
        report("(q@W +C) *S", (y + C) * S_f32, B)
        report("q@W *S +C", y * S_f32 + C, B)
    yt = q @ W.T                    # transB=1 (我此前的错误方向)
    report("q@W.T *S", (yt) * S_f32, B)
    if C is not None:
        report("(q@W.T+C)*S", (yt + C) * S_f32, B)
    print()
