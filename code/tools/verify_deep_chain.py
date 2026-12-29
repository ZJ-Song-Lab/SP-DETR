# -*- coding: utf-8 -*-
"""深层 decoder 链验证 (rows 92/102/97/93): opset16 子图修复 InvalidGraph.

根因: 图声明 opset11 却含 GridSample (opset16 算子); Unsqueeze/ReduceSum
axes 为 attribute 形式 (opset13 起应为输入); GridSample mode/padding_mode
属性 type 异常 (STRING 而非 INT).

修复: opset16 构建 + 节点转换:
  - Unsqueeze/ReduceSum: axes attr -> int64 initializer 输入
  - GridSample: mode/padding_mode 属性强制转 INT
验证: 给定 board taps (含上游污染数据), board 本链 MatMul 计算是否忠实.
  - V1: q = clip(round(X*sa)+offa)   (offset 生效)
  - V7: q = clip(round(X*sa))        (板上实测语义)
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


def convert_node(n, extra_inits):
    """opset11 attribute 形式 -> opset16 输入/属性形式 (深拷贝)."""
    nc = onnx.NodeProto()
    nc.CopyFrom(n)
    if nc.op_type == "Unsqueeze" and len(nc.input) == 1:
        axes = list(next(a.ints for a in nc.attribute if a.name == "axes"))
        nm = (nc.name or "u") + "_axes"
        extra_inits.append(numpy_helper.from_array(np.array(axes, dtype=np.int64), nm))
        nc.input.append(nm)
        del nc.attribute[:]
    elif nc.op_type == "ReduceSum" and len(nc.input) == 1:
        keep = []
        for a in nc.attribute:
            if a.name == "axes":
                nm = (nc.name or "rs") + "_axes"
                extra_inits.append(numpy_helper.from_array(
                    np.array(list(a.ints), dtype=np.int64), nm))
                nc.input.append(nm)
            else:                      # keepdims / noop_with_empty_axes
                keep.append(a)
        del nc.attribute[:]
        nc.attribute.extend(keep)
    elif nc.op_type == "GridSample":
        keep = []
        for a in nc.attribute:
            if a.name == "mode":
                keep.append(helper.make_attribute("mode", "bilinear"))
            elif a.name == "padding_mode":
                keep.append(helper.make_attribute("padding_mode", "zeros"))
            else:
                keep.append(a)
        del nc.attribute[:]
        nc.attribute.extend(keep)
    return nc


def get_X(XNAME):
    """子图 (opset16): XNAME 上游到 Dequant/图输入; 结果缓存."""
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
    if need_nodes:
        order = {id(n): i for i, n in enumerate(gq.node)}
        need_nodes = sorted(need_nodes, key=lambda n: order[id(n)])
        extra_inits = []
        cnodes = [convert_node(n, extra_inits) for n in need_nodes]
        inits = {i for n in cnodes for i in n.input if i in qinit}
        sub = helper.make_graph(
            cnodes, "s",
            [helper.make_tensor_value_info(tt, onnx.TensorProto.FLOAT, None)
             for tt in tap_inputs + extra_inputs],
            [helper.make_tensor_value_info(XNAME, onnx.TensorProto.FLOAT, None)],
            [i for i in gq.initializer if i.name in inits] + extra_inits)
        m = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 16)])
        m.ir_version = 9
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


print(f"{'row':>4s} {'链名':45s} {'offa':>7s} {'V1corr':>8s} {'V7corr':>8s} {'V7slope':>8s} {'V7maxd':>9s}  结论")
for r in (92, 102, 97, 93, 103):
    t = tmeta[r]
    tap = t["tap"]
    name = "/".join(tap.split("/")[-3:])
    dq = qprod[tap]
    prev = qprod[dq.input[0]]
    if prev.op_type == "Add":
        mm = qprod[prev.input[0]]
        bias = qinit[prev.input[1]].astype(np.float64)
    else:
        mm = prev
        bias = None
    qn = qprod[mm.input[0]]
    sa = next(a.f for a in qn.attribute if a.name == "scale")
    offa = next((a.f for a in qn.attribute if a.name == "offset"), 0.0)
    S = decode_S(qinit[dq.input[1]])
    W = qinit[mm.input[1]].astype(np.float64)
    X = get_X(qn.input[0]).astype(np.float64)
    B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64)
    accV7 = np.clip(np.round(X * sa), -128, 127) @ W
    accV1 = np.clip(np.round(X * sa) + offa, -128, 127) @ W
    iv7 = ((accV7 + bias) * S if bias is not None else accV7 * S).ravel()
    iv1 = ((accV1 + bias) * S if bias is not None else accV1 * S).ravel()
    b = B.ravel()
    cc1 = np.corrcoef(iv1, b)[0, 1]
    cc7 = np.corrcoef(iv7, b)[0, 1]
    m = np.abs(iv7) > 1e-9
    sl7 = float(np.median(b[m] / iv7[m])) if m.any() else float("nan")
    md7 = float(np.abs(iv7 - b).max())
    if cc7 > 0.999:
        verdict = "V7忠实(异常=上游污染)"
    elif cc1 > 0.999:
        verdict = "V1忠实(offset生效?!)"
    else:
        verdict = "两语义均不忠实 -> 独立损坏"
    print(f"{r:4d} {name:45s} {offa:7.1f} {cc1:8.4f} {cc7:8.4f} {sl7:8.3f} {md7:9.3f}  {verdict}")
