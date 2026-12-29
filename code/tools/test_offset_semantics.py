# -*- coding: utf-8 -*-
"""板上 AscendQuant offset 语义穷举: 对崩链测试多种 q 公式, 找 corr->1 的真实语义.

崩链: 83/85/94 (offa=-128 大崩), 93/103 (offa=-1 中崩), 6 (offa=-1 轻微).
变体: q 公式 = round(X*sa) ± offa / round(X*sa ± offa), clip 域 [-128,127] vs [0,255].
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
tapidx = {t["tap"]: i for i, t in enumerate(tmeta)}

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

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
_cache = {}


def get_X(XNAME):
    if XNAME in _cache:
        return _cache[XNAME]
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
    if need_nodes:
        order = {id(n): i for i, n in enumerate(gq.node)}
        need_nodes = sorted(need_nodes, key=lambda n: order[id(n)])
        inits = {i for n in need_nodes for i in n.input if i in qinit}
        sub = helper.make_graph(
            need_nodes, "s",
            [helper.make_tensor_value_info(tt, onnx.TensorProto.FLOAT, None)
             for tt in tap_inputs + extra_inputs],
            [helper.make_tensor_value_info(XNAME, onnx.TensorProto.FLOAT, None)],
            [i for i in gq.initializer if i.name in inits])
        m = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
        m.ir_version = 8
        sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
        feeds = {tt: np.asarray(brd[f"out_{tapidx[tt]+2}"], dtype=np.float32) for tt in tap_inputs}
        feeds.update({tt: x0 for tt in extra_inputs})
        X = sess.run(None, feeds)[0]
    else:
        X = x0
    _cache[XNAME] = X
    return X


VARIANTS = {
    "V1 +offa i8":   lambda x, sa, o: np.clip(np.round(x * sa) + o, -128, 127),
    "V2 +offa u8":   lambda x, sa, o: np.clip(np.round(x * sa) + o, 0, 255),
    "V3 -offa i8":   lambda x, sa, o: np.clip(np.round(x * sa) - o, -128, 127),
    "V4 -offa u8":   lambda x, sa, o: np.clip(np.round(x * sa) - o, 0, 255),
    "V5 round(sx+o) i8": lambda x, sa, o: np.clip(np.round(x * sa + o), -128, 127),
    "V6 round(sx-o) i8": lambda x, sa, o: np.clip(np.round(x * sa - o), -128, 127),
    "V7 nooffa i8":  lambda x, sa, o: np.clip(np.round(x * sa), -128, 127),
    "V8 -offa u8-128": lambda x, sa, o: np.clip(np.round(x * sa) - o, 0, 255) - 128,
    "V9 +offa u8-128": lambda x, sa, o: np.clip(np.round(x * sa) + o, 0, 255) - 128,
}

for r in (83, 85, 94, 93, 6):
    t = tmeta[r]
    dq = qprod[t["tap"]]
    prev = qprod[dq.input[0]]
    mm = qprod[prev.input[0]]
    bias = qinit[prev.input[1]].astype(np.float64)
    qn = qprod[mm.input[0]]
    sa = next(a.f for a in qn.attribute if a.name == "scale")
    offa = next((a.f for a in qn.attribute if a.name == "offset"), 0.0)
    Sraw = np.asarray(qinit[dq.input[1]])
    S = (Sraw.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) \
        .view(np.float32).astype(np.float64).ravel()[0]
    W = qinit[mm.input[1]].astype(np.float64)
    X = get_X(qn.input[0]).astype(np.float64)
    B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64).ravel()
    xs = X * sa
    print(f"\n=== row {r} {t['tap'][-55:]}: sa={sa:.4f} offa={offa} S={S:.6g}")
    print(f"    X*sa 范围: [{xs.min():.1f}, {xs.max():.1f}]")
    for nm, f in VARIANTS.items():
        q = f(X, sa, offa)
        acc = q @ W
        ideal = ((acc + bias) * S).ravel()
        cc = np.corrcoef(ideal, B)[0, 1]
        m = np.abs(ideal) > 1e-9
        slope = np.median(B[m] / ideal[m]) if m.any() else float("nan")
        mark = "  <<<<" if cc > 0.999 else ""
        print(f"    {nm:20s}: corr={cc:.6f} slope={slope:8.3f} maxdiff={np.abs(ideal-B).max():9.3f}{mark}")
