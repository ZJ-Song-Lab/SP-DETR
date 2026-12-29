# -*- coding: utf-8 -*-
"""gamma 扫描: 检验 AscendQuant scale 被板上 ATC 重标定假设.

假设: board q = round(X * gamma * sa) (ATC fusion 重标定 scale, row73/79 先例)
  ideal(gamma) = (clip(round(X*gamma*sa)) @ Wq + bias_q) * S
扫 gamma 找 corr 峰值. 峰值 corr>0.99 -> 链忠实, 仅 scale 被重标定 (良性/可补偿).
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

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

brd = np.load(RUNS / "tap_board_fixed4_000011.npz")

# 复用 analyze_deep_anomaly 的子图缓存逻辑太重; 直接从其运行结果缓存 X
# 这里用 npz 缓存: 先由 analyze 脚本风格重建 (简化: 直接 import 其 get_X via exec)
import importlib.util
spec = importlib.util.spec_from_file_location(
    "ada", Path(__file__).with_name("analyze_deep_anomaly.py"))

# 为避免重复 200 行, 手动内联最小 get_X (与 analyze_deep_anomaly 相同)
import onnxruntime as ort
from onnx import helper, numpy_helper

gin = {i.name for i in gq.input}
x0 = np.load(RUNS / "dump_input_000011.npy")
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
_sub_cache = {}


def convert_node(n, extra_inits):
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
            else:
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


def sweep_gamma(r, gammas):
    t = tmeta[r]
    tap = t["tap"]
    name = "/".join(tap.split("/")[-3:])
    dq = qprod[tap]
    prev = qprod[dq.input[0]]
    if prev.op_type == "Add":
        mm = qprod[prev.input[0]]
        bias = qinit[prev.input[1]].astype(np.float64)
    else:
        mm, bias = prev, None
    qn = qprod[mm.input[0]]
    sa = next(a.f for a in qn.attribute if a.name == "scale")
    offa = next((a.f for a in qn.attribute if a.name == "offset"), 0.0)
    S = decode_S(qinit[dq.input[1]])
    W = qinit[mm.input[1]].astype(np.float64)
    X = get_X(qn.input[0]).astype(np.float64)
    B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64).ravel()
    acc0 = np.clip(np.round(X * sa), -128, 127)   # gamma=1 的 q
    acc0 = acc0 @ W
    print(f"\nrow {r} {name} (offa={offa}, sa={sa:.4f}):")
    best = (0, 0)
    for gm in gammas:
        # gamma 重标定: q_gm ~ round(X*gm*sa) = round(gm * (X*sa))
        # 近似: 由 q0 整数域缩放不可逆, 用 X*gm*sa 直接重算
        q = np.clip(np.round(X * sa * gm), -128, 127)
        acc = q @ W
        ideal = ((acc + bias) * S if bias is not None else acc * S).ravel()
        cc = np.corrcoef(ideal, B)[0, 1]
        if cc > best[1]:
            best = (gm, cc)
        print(f"  gamma={gm:.3f}: corr={cc:.5f}")
    # 精细扫
    lo, hi = best[0] - 0.02, best[0] + 0.02
    for gm in np.linspace(lo, hi, 9):
        q = np.clip(np.round(X * sa * gm), -128, 127)
        acc = q @ W
        ideal = ((acc + bias) * S if bias is not None else acc * S).ravel()
        cc = np.corrcoef(ideal, B)[0, 1]
        if cc > best[1]:
            best = (gm, cc)
    q = np.clip(np.round(X * sa * best[0]), -128, 127)
    acc = q @ W
    ideal = ((acc + bias) * S if bias is not None else acc * S).ravel()
    md = float(np.abs(ideal - B).max())
    print(f"  >>> best gamma={best[0]:.4f} corr={best[1]:.6f} maxdiff={md:.4f}")


sweep_gamma(93, np.arange(0.6, 1.02, 0.05))
sweep_gamma(103, np.arange(0.6, 1.02, 0.05))
sweep_gamma(97, np.arange(0.2, 1.02, 0.05))
