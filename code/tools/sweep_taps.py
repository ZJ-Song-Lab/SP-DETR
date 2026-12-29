# -*- coding: utf-8 -*-
"""tapall 全链扫描: 每链 board 上游 tap -> 理想子图 -> ideal int8 conv -> vs board 本链 tap.

对 99 个 Dequant tap 逐一:
  1. 子图: 输出 = conv 输入 (Quant 的输入), 输入 = 更上游 Dequant tap (board) + 图输入
  2. ideal conv: q=clip(round(X*sa)) -> Conv(Wq) -> *S (per-channel)
  3. 对比 board 本链 tap: corr / slope / maxdiff

已知锚点: row72 slope=0.999 (无缩放), row73 slope=0.306 (缩放).
目标: 缩放/损坏链在全图的分布 -> root cause 范围.
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
tap_idx = {t["tap"]: i for i, t in enumerate(tmeta)}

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


def decode_S(v):
    v = np.asarray(v)
    if v.dtype in (np.int64, np.uint64):
        return (v.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) \
            .view(np.float32).astype(np.float64)
    return v.astype(np.float64)


def build_subgraph_to(XNAME):
    """收集 XNAME 的上游子图; AscendDequant 输出与图输入变为子图输入."""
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
    return need_nodes, tap_inputs, extra_inputs


results = []
for r, t in enumerate(tmeta):
    tap = t["tap"]
    name = "/".join(tap.split("/")[-3:])
    try:
        dq = qprod[tap]
        conv = qprod[dq.input[0]]
        if conv.op_type != "Conv":
            results.append((r, name, t["op"], None, None, None, None, f"skip prev={conv.op_type}"))
            continue
        qn = qprod.get(conv.input[0])
        if qn is None or qn.op_type != "AscendQuant":
            results.append((r, name, t["op"], None, None, None, None, "skip no-quant"))
            continue
        sa = next(a.f for a in qn.attribute if a.name == "scale")
        offa = next((a.f for a in qn.attribute if a.name == "offset"), 0.0)
        S = decode_S(qinit[dq.input[1]])
        W = qinit[conv.input[1]].astype(np.float32)
        attrs = {a.name: (list(a.ints) if a.ints else a.i) for a in conv.attribute}
        cattrs = {k: v for k, v in attrs.items()
                  if k in ("pads", "kernel_shape", "strides", "dilations", "group")}

        XNAME = qn.input[0]
        need_nodes, tap_inputs, extra_inputs = build_subgraph_to(XNAME)
        if need_nodes:
            inits = {i for n in need_nodes for i in n.input if i in qinit}
            sub = helper.make_graph(
                need_nodes, "s",
                [helper.make_tensor_value_info(tt, onnx.TensorProto.FLOAT, None)
                 for tt in tap_inputs + extra_inputs],
                [helper.make_tensor_value_info(XNAME, onnx.TensorProto.FLOAT, None)],
                [i for i in gq.initializer if i.name in inits])
            mm = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
            mm.ir_version = 8
            sess = ort.InferenceSession(mm.SerializeToString(), so, providers=["CPUExecutionProvider"])
            feeds = {}
            for tt in tap_inputs:
                feeds[tt] = np.asarray(brd[f"out_{tap_idx[tt]+2}"], dtype=np.float32)
            for tt in extra_inputs:
                feeds[tt] = x0
            Xr = sess.run(None, feeds)[0]
        else:
            Xr = x0
            for tt in tap_inputs:
                assert False, "空子图不应有 tap"

        qv = np.clip(np.round(Xr.astype(np.float64) * sa), -128, 127).astype(np.float32)
        cnv = helper.make_node("Conv", ["q", "w"], ["y"], **cattrs)
        cg = helper.make_graph([cnv], "c",
                               [helper.make_tensor_value_info("q", onnx.TensorProto.FLOAT, None)],
                               [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
                               [numpy_helper.from_array(W, "w")])
        cm = helper.make_model(cg, opset_imports=[onnx.helper.make_opsetid("", 11)])
        cm.ir_version = 8
        cs = ort.InferenceSession(cm.SerializeToString(), so, providers=["CPUExecutionProvider"])
        acc = cs.run(None, {"q": qv})[0].astype(np.float64)
        if S.ndim == 1 and S.size > 1 and acc.ndim == 4:
            Bloc = acc * S[None, :, None, None]
        else:
            Bloc = acc * S
        B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64)
        a, b = Bloc.ravel(), B.ravel()
        if a.shape != b.shape:
            results.append((r, name, t["op"], None, None, None, None,
                            f"shape {a.shape} vs {b.shape}"))
            continue
        cc = np.corrcoef(a, b)[0, 1]
        m = np.abs(a) > 1e-9
        slope = float(np.median(b[m] / a[m])) if m.any() else float("nan")
        results.append((r, name, t["op"], cc, slope, float(np.abs(a - b).max()), offa, ""))
    except Exception as e:
        results.append((r, name, t["op"], None, None, None, None,
                        f"ERR {type(e).__name__}: {str(e)[:70]}"))
    if (r + 1) % 10 == 0 or r == len(tmeta) - 1:
        print(f"... {r+1}/{len(tmeta)}", flush=True)

print(f"\n{'row':>4s} {'op':10s} {'corr':>8s} {'slope':>7s} {'maxdiff':>10s} {'offa':>6s}  链名")
n_ok = n_slope = n_corr = 0
for r, name, op, cc, slope, mx, offa, err in results:
    if cc is None:
        print(f"{r:4d} {op:10s} {'-':>8s} {'-':>7s} {'-':>10s} {'-':>6s}  {name}  [{err}]")
        continue
    n_ok += 1
    flag = ""
    if slope is not None and not np.isnan(slope) and (slope < 0.9 or slope > 1.1):
        flag += " <<<SLOPE"
        n_slope += 1
    if cc < 0.99:
        flag += " <<<CORR"
        n_corr += 1
    print(f"{r:4d} {op:10s} {cc:8.4f} {slope:7.3f} {mx:10.3f} {offa:6.2f}  {name}{flag}")
print(f"\n统计: 有效 {n_ok}, slope 异常 {n_slope}, corr<0.99 {n_corr}")
