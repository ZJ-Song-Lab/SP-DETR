# -*- coding: utf-8 -*-
"""全链扫描: 每条量化 Conv 链 board tap vs 理想 int8 执行的 corr/slope.

分类 1x1 / 3x3 / DW / MatMul -> 定 bug 范围 (ATC 3x3 全局 or 局部).
X 尽量直接用 board tap (上一链 Dequant 输出), 否则 rebuild 子图.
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

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

IMG = "000011"
brd = np.load(RUNS / f"tap_board_fixed4_{IMG}.npz")
x0 = np.load(RUNS / f"dump_input_{IMG}.npy")
gin = {i.name for i in gq.input}


def get_board_tap(tname):
    i = tap_idx.get(tname)
    if i is None:
        return None
    return np.asarray(brd[f"out_{i+2}"], dtype=np.float64)


def rebuild(tname):
    """从 board tap 重建非 tap 张量 (fp32 段子图)."""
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


def conv_gen(q, W, grp):
    """int 量化激活上的分组 conv, q (C,H,W) float64, W (O,C/groups,kh,kw)."""
    C, H, Wd = q.shape
    kh, kw = W.shape[2], W.shape[3]
    if grp == 1:
        qp = np.pad(q, ((0, 0), (kh // 2, kh // 2), (kw // 2, kw // 2)))
        out = np.zeros((W.shape[0], H, Wd))
        for i in range(kh):
            for j in range(kw):
                out += np.tensordot(W[:, :, i, j], qp[:, i:i+H, j:j+Wd], axes=([1], [0]))
        return out
    # group conv (DW): W (C, 1, kh, kw)
    qp = np.pad(q, ((0, 0), (kh // 2, kh // 2), (kw // 2, kw // 2)))
    out = np.zeros((W.shape[0], H, Wd))
    cpg = W.shape[1]
    for c in range(W.shape[0]):
        src = qp[c * grp // W.shape[0]] if False else qp[c]
        acc = np.zeros((H, Wd))
        for i in range(kh):
            for j in range(kw):
                acc += W[c, 0, i, j] * qp[c, i:i+H, j:j+Wd]
        out[c] = acc
    return out


rows = []
Xcache = {}
n_rebuild = 0
for r, t in enumerate(meta):
    tap = t["tap"]
    dq = qprod.get(tap)
    if dq is None or dq.op_type != "AscendDequant":
        rows.append((r, tap.split("/")[-1][:40], "-", "-", "-", "-"))
        continue
    conv = qprod.get(dq.input[0])
    if conv is None or conv.op_type != "Conv":
        rows.append((r, tap.split("/")[-1][:40], "nonConv", "-", "-", "-"))
        continue
    qnode = qprod.get(conv.input[0])
    if qnode is None or qnode.op_type != "AscendQuant":
        rows.append((r, tap.split("/")[-1][:40], "nonQ", "-", "-", "-"))
        continue
    sa = next((a.f for a in qnode.attribute if a.name == "scale"), None)
    if sa is None:
        rows.append((r, tap.split("/")[-1][:40], "noSa", "-", "-", "-"))
        continue
    S = qinit[dq.input[1]]
    S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
    Wq = qinit[conv.input[1]].astype(np.float64)
    grp = next((a.i for a in conv.attribute if a.name == "group"), 1)
    kh, kw = Wq.shape[2], Wq.shape[3]
    ktag = f"{kh}x{kw}" + (f"/g{grp}" if grp > 1 else "")

    Xname = qnode.input[0]
    if Xname in Xcache:
        X = Xcache[Xname]
    elif tap_idx.get(Xname) is not None:
        X = get_board_tap(Xname)
        Xcache[Xname] = X
    else:
        X = rebuild(Xname)
        Xcache[Xname] = X
        n_rebuild += 1

    B = get_board_tap(tap)[0]
    q = np.clip(np.round(X.astype(np.float64) * sa), -128, 127)
    if q.ndim == 4:
        q = q[0]
    ideal = conv_gen(q, Wq, grp if grp > 1 else 1) * S_f32[:, None, None]
    a, b = ideal.ravel(), B.ravel()
    cc = np.corrcoef(a, b)[0, 1]
    m = np.abs(a) > 1e-9
    slope = np.median(b[m] / a[m])
    rows.append((r, tap.split("/")[-1][:40], ktag, f"{cc:.3f}", f"{slope:.3f}", B.shape[-1]))

print(f"rebuild 子图数: {n_rebuild}")
print(f"{'r':>3} {'节点':40s} {'kern':>7} {'corr':>6} {'slope':>7} {'W':>4}")
for r, name, k, cc, sl, w in rows:
    print(f"{r:>3} {name:40s} {k:>7} {cc:>6} {sl:>7} {w:>4}")

# ---- 汇总 ----
stat = {}
for r, name, k, cc, sl, w in rows:
    if k in ("-", "nonConv", "nonQ", "noSa"):
        continue
    stat.setdefault(k, []).append((float(cc), float(sl)))
print("\n== 汇总 (corr / slope 分布) ==")
for k, v in sorted(stat.items()):
    cs = np.array([x[0] for x in v])
    ss = np.array([x[1] for x in v])
    print(f"  {k:>7}: n={len(v):3d}  corr p10={np.percentile(cs,10):.3f} p50={np.percentile(cs,50):.3f} "
          f"p90={np.percentile(cs,90):.3f}   slope p10={np.percentile(ss,10):.3f} p50={np.percentile(ss,50):.3f} p90={np.percentile(ss,90):.3f}")

np.savez(RUNS / "scan_chains_summary.npz",
         rows=np.array([(r, k, c if isinstance(c, float) else -1, s if isinstance(s, float) else -1)
                        for r, n, k, c, s, w in rows if k not in ("-", "nonConv", "nonQ", "noSa")],
                       dtype=object))
print("saved scan_chains_summary.npz")
