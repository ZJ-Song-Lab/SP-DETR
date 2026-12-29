# -*- coding: utf-8 -*-
"""rows 93/103/97 异常性质分析: per-channel / per-token slope 结构.

假设: board ≈ k_c * V7_ideal + c0 (逐通道线性). 若 k_c 跨通道一致 ->
ATC fusion 重标定 (良性, row73/79 先例); 若 k_c 分散 -> 结构性损坏.
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

import importlib.util

spec = importlib.util.spec_from_file_location(
    "vdc", Path(__file__).with_name("verify_deep_chain.py"))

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

# 复用 verify_deep_chain 的子图构建 (opset16+转换) —— 直接 import 会执行主循环, 手动复制核心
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


def analyze(r):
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
    B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64)
    q = np.clip(np.round(X * sa), -128, 127)
    acc = q @ W
    ideal = ((acc + bias) * S if bias is not None else acc * S)
    print(f"\n== row {r} {name} (offa={offa}, shape={B.shape}) ==")
    a, b = ideal.ravel(), B.ravel()
    print(f"  global: corr={np.corrcoef(a, b)[0,1]:.4f} "
          f"slope={np.median(b[np.abs(a)>1e-9]/a[np.abs(a)>1e-9]):.3f}")
    # 逐通道线性拟合: b_c = k_c * a_c + c0_c
    ideal2 = ideal.reshape(-1, ideal.shape[-1]) if ideal.ndim > 2 else ideal
    B2 = B.reshape(-1, B.shape[-1]) if B.ndim > 2 else B
    if ideal2.ndim == 1:
        print("  1D, skip per-channel")
        return
    C = ideal2.shape[1]
    ks, c0s, r2s = [], [], []
    for c in range(C):
        ac, bc = ideal2[:, c], B2[:, c]
        if ac.std() < 1e-12:
            continue
        A = np.vstack([ac, np.ones_like(ac)]).T
        coef, *_ = np.linalg.lstsq(A, bc, rcond=None)
        pred = A @ coef
        ss = ((bc - bc.mean())**2).sum()
        r2 = 1 - ((bc - pred)**2).sum() / max(ss, 1e-12)
        ks.append(coef[0]); c0s.append(coef[1]); r2s.append(r2)
    ks, c0s, r2s = map(np.array, (ks, c0s, r2s))
    print(f"  per-ch k: p10={np.percentile(ks,10):.3f} p50={np.median(ks):.3f} "
          f"p90={np.percentile(ks,90):.3f}  (cv={ks.std()/abs(np.median(ks)):.3f})")
    print(f"  per-ch c0: p50={np.median(c0s):.4f} p90={np.percentile(np.abs(c0s),90):.4f}")
    print(f"  per-ch R2: p10={np.percentile(r2s,10):.4f} p50={np.median(r2s):.4f}")
    # 逐 token (若 3D: tokens = 前 2 维展平)
    if B.ndim == 3:
        T = B.shape[0] * B.shape[1]
        it = ideal.reshape(T, -1); bt = B.reshape(T, -1)
        kt = []
        for i in range(0, T, max(T // 300, 1)):
            ai, bi = it[i], bt[i]
            if ai.std() < 1e-12:
                continue
            k = (ai * bi).sum() / max((ai * ai).sum(), 1e-12)
            kt.append(k)
        kt = np.array(kt)
        print(f"  per-token k: p10={np.percentile(kt,10):.3f} p50={np.median(kt):.3f} "
              f"p90={np.percentile(kt,90):.3f}  (cv={kt.std()/abs(np.median(kt)):.3f})")
    # q 饱和率
    sat = ((X * sa >= 127.4) | (X * sa <= -127.4)).mean()
    print(f"  q 饱和率={sat*100:.1f}%  |X| p99={np.percentile(np.abs(X),99):.3f} sa={sa:.4f}")


for r in (93, 103, 97):
    analyze(r)
