# -*- coding: utf-8 -*-
"""检验假设: ATC 丢失 per-channel 权重 scale -> k_c (逐通道 board/理想 slope) 与 1/sw 相关.

k_c = 逐通道最优 scale / S_f32  (board[c] ≈ k_c * acc[c] * S_f32[c])
sw[c] = median(Wq[c]/W_fp32[c])  (图内 per-channel 权重量化 scale)
若 k_c * sw[c] ≈ 常数 -> Dequant 丢了 sw (用标量近似) => root cause.
对照 row 72 (1x1, 正常).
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

mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp = mfp.graph
fp_init = {i.name: numpy_helper.to_array(i) for i in gfp.initializer}
prod_fp = {}
for n in gfp.node:
    for o in n.output:
        if o:
            prod_fp[o] = n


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


def convk(q, W):
    if q.ndim == 4:
        q = q[0]
    C_in, H, Wd = q.shape
    k = W.shape[2]
    if k == 1:
        return np.einsum("ihw,oi->ohw", q, W[:, :, 0, 0])
    qp = np.pad(q, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros((W.shape[0], H, Wd), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            x = qp[:, i:i+H, j:j+Wd]
            out += np.tensordot(W[:, :, i, j], x, axes=([1], [0]))
    return out


def analyze(r, tag):
    tap = meta[r]["tap"]
    dq = qprod[tap]
    conv = qprod[dq.input[0]]
    qnode = qprod[conv.input[0]]
    sa = next(a.f for a in qnode.attribute if a.name == "scale")
    S = qinit[dq.input[1]]
    S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
    Wq = qinit[conv.input[1]]
    W = Wq.astype(np.float64)
    B = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]

    # fp32 图同 tap 的生产者 Conv -> 原始权重
    cf = prod_fp.get(tap)
    assert cf is not None and cf.op_type == "Conv", (r, tap)
    Wfp = fp_init[cf.input[1]].astype(np.float64)  # (O,I,kh,kw)
    O = Wq.shape[0]
    # per-channel sw
    sw = np.zeros(O)
    for c in range(O):
        a = Wq[c].astype(np.float64)
        b = Wfp[c]
        m = (np.abs(b) > 1e-12) & (np.abs(a) > 0)
        sw[c] = np.median(a[m] / b[m]) if m.any() else 1.0

    Xb = rebuild(qnode.input[0], "board")
    q = np.clip(np.round(Xb.astype(np.float64) * sa), -128, 127)
    acc = convk(q, W)
    pred_unit = acc * S_f32[:, None, None]  # = conv(q, Wq) * S

    # k_c: 逐通道最优 board[c] = k_c * pred_unit[c]
    k_c = np.zeros(O)
    for c in range(O):
        d = (pred_unit[c] ** 2).sum()
        k_c[c] = (B[c] * pred_unit[c]).sum() / d if d > 1e-9 else np.nan

    # 自洽性: S_f32 * sa * sw 应 ≈ 1 (输出 = W_fp32 系数)
    chk = S_f32 * sa * sw
    print(f"\n===== row {r} {tag} =====")
    print(f"S_f32*sa*sw: p10={np.percentile(chk,10):.4f} p50={np.percentile(chk,50):.4f} "
          f"p90={np.percentile(chk,90):.4f}  (理论=1)")
    print(f"sw per-channel: p10={np.percentile(sw,10):.1f} p50={np.percentile(sw,50):.1f} "
          f"p90={np.percentile(sw,90):.1f}  分散={np.percentile(sw,90)/np.percentile(sw,10):.2f}x")
    print(f"k_c: p10={np.nanpercentile(k_c,10):.4f} p50={np.nanpercentile(k_c,50):.4f} "
          f"p90={np.nanpercentile(k_c,90):.4f}  分散={np.nanpercentile(k_c,90)/np.nanpercentile(k_c,10):.2f}x")
    cc = np.corrcoef(k_c, 1.0 / sw)[0, 1]
    print(f"corr(k_c, 1/sw) = {cc:+.4f}")
    prod = k_c * sw
    print(f"k_c*sw: p10={np.nanpercentile(prod,10):.4f} p50={np.nanpercentile(prod,50):.4f} "
          f"p90={np.nanpercentile(prod,90):.4f}  cv={np.nanstd(prod)/np.nanmean(prod):.3f}")
    prod2 = k_c * sw * sa * S_f32
    print(f"k_c*sw*sa*S: p10={np.nanpercentile(prod2,10):.4f} p50={np.nanpercentile(prod2,50):.4f} "
          f"p90={np.nanpercentile(prod2,90):.4f}")
    # k_c vs sw 的前 10 通道明细
    print("c, sw, k_c, k_c*sw (前 10):")
    for c in range(min(10, O)):
        print(f"  {c:3d}  {sw[c]:8.1f}  {k_c[c]:8.4f}  {k_c[c]*sw[c]:8.3f}")
    return k_c, sw


analyze(72, "projector cv1 1x1 (正常)")
analyze(73, "m.0/cv1 3x3 (崩)")
