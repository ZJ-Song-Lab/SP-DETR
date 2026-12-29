# -*- coding: utf-8 -*-
"""MatMul/Gemm 链全扫描 (96 链): board 上游 -> 理想子图 -> ideal 量化 MatMul -> vs board tap.

语义 (row 0 已验证): tap = (clip(round(X*sa)+offa) @ Wq + bias_q) * S
  - MatMul 链: bias_q 为 fp32 (Add 在 Dequant 前, 量化域数值)
  - Gemm 链:   bias 为 int32, Gemm attrs 原样重建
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

_sub_cache = {}


def get_X(XNAME):
    """子图: XNAME 上游到 Dequant/图输入; 结果缓存."""
    if XNAME in _sub_cache:
        return _sub_cache[XNAME]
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
    _sub_cache[XNAME] = X
    return X


def decode_S(v):
    v = np.asarray(v)
    if v.dtype in (np.int64, np.uint64):
        return (v.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) \
            .view(np.float32).astype(np.float64).ravel()[0]
    return float(np.ravel(v)[0])


results = []
n_off = 0
for r, t in enumerate(tmeta):
    tap = t["tap"]
    name = "/".join(tap.split("/")[-3:])
    try:
        dq = qprod[tap]
        prev = qprod[dq.input[0]]
        if prev.op_type == "Add":
            mm = qprod[prev.input[0]]
            bias = qinit[prev.input[1]].astype(np.float64)
            gemm_attrs = None
        elif prev.op_type in ("MatMul", "Gemm"):
            mm = prev
            bias = None
            gemm_attrs = {a.name: (a.i if a.type == 2 else a.f) for a in prev.attribute}
        else:
            results.append((r, name, None, None, None, f"skip prev={prev.op_type}"))
            continue
        qn = qprod[mm.input[0]]
        sa = next(a.f for a in qn.attribute if a.name == "scale")
        offa = next((a.f for a in qn.attribute if a.name == "offset"), 0.0)
        S = decode_S(qinit[dq.input[1]])
        W = qinit[mm.input[1]].astype(np.float64)
        X = get_X(qn.input[0]).astype(np.float64)
        q = np.clip(np.round(X * sa) + offa, -128, 127)
        if mm.op_type == "Gemm":
            assert q.ndim == 2, q.shape
            bi = qinit[mm.input[2]].astype(np.float64) if len(mm.input) > 2 and mm.input[2] in qinit else None
            gnode = helper.make_node("Gemm", ["q", "w", "b"], ["y"],
                                     **{k: v for k, v in (gemm_attrs or {}).items()
                                        if k in ("transA", "transB", "alpha", "beta")})
            gg = helper.make_graph([gnode], "g",
                                   [helper.make_tensor_value_info("q", onnx.TensorProto.FLOAT, None)],
                                   [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
                                   [numpy_helper.from_array(W.astype(np.float32), "w"),
                                    numpy_helper.from_array((bi if bi is not None else np.zeros(W.shape[1])).astype(np.float32), "b")])
            gm = helper.make_model(gg, opset_imports=[onnx.helper.make_opsetid("", 11)])
            gm.ir_version = 8
            gs = ort.InferenceSession(gm.SerializeToString(), so, providers=["CPUExecutionProvider"])
            acc = gs.run(None, {"q": q.astype(np.float32)})[0].astype(np.float64)
            ideal = acc * S
        else:
            acc = q @ W
            ideal = (acc + bias) * S
        B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64)
        a, b = ideal.ravel(), B.ravel()
        if a.shape != b.shape:
            results.append((r, name, None, None, None, f"shape {a.shape} vs {b.shape}"))
            continue
        cc = np.corrcoef(a, b)[0, 1]
        m = np.abs(a) > 1e-9
        slope = float(np.median(b[m] / a[m])) if m.any() else float("nan")
        results.append((r, name, cc, slope, float(np.abs(a - b).max()),
                        f"offa={offa}" if offa != 0 else ""))
        if offa != 0:
            n_off += 1
    except Exception as e:
        results.append((r, name, None, None, None, f"ERR {type(e).__name__}: {str(e)[:60]}"))
    if (r + 1) % 20 == 0 or r == len(tmeta) - 1:
        print(f"... {r+1}/{len(tmeta)}", flush=True)

print(f"\n{'row':>4s} {'corr':>8s} {'slope':>7s} {'maxdiff':>10s}  链名")
n_ok = n_bad = 0
for r, name, cc, slope, mx, err in results:
    if cc is None:
        print(f"{r:4d} {'-':>8s} {'-':>7s} {'-':>10s}  {name}  [{err}]")
        continue
    n_ok += 1
    flag = ""
    if slope is not None and not np.isnan(slope) and (slope < 0.9 or slope > 1.1):
        flag += " <<<SLOPE"
    if cc < 0.99:
        flag += " <<<CORR"
        n_bad += 1
    print(f"{r:4d} {cc:8.4f} {slope:7.3f} {mx:10.3f}  {name}{flag}{('  ['+err+']') if err else ''}")
print(f"\n统计: 有效 {n_ok}, corr<0.99 {n_bad}, offa!=0 链 {n_off}")
