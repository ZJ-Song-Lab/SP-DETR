# -*- coding: utf-8 -*-
"""row 73 (m.0/cv1, 3x3 Conv) 逐通道诊断:
- 逐通道 ratio/corr (board vs 理想 acc*S_f32) -> 看 16 通道周期模式 (C0=16 布局错位)
- 通道置换假设 (fracz / 块转置) 的 corr
- 空间转置假设 (32x32 H/W 交换)
- board 全 0 通道统计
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


r = 73
tap = meta[r]["tap"]
dq = qprod[tap]
conv = qprod[dq.input[0]]
qnode = qprod[conv.input[0]]
sa = next(a.f for a in qnode.attribute if a.name == "scale")
S = qinit[dq.input[1]]
S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
W = qinit[conv.input[1]].astype(np.float64)
B = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]  # (128,32,32)

Xb = rebuild(qnode.input[0], "board")
q = np.clip(np.round(Xb.astype(np.float64) * sa), -128, 127)
if q.ndim == 4:
    q = q[0]
acc = conv3x3(q, W)
pred = acc * S_f32[:, None, None]
C = B.shape[0]
print(f"row 73: B{B.shape} acc{acc.shape} q range [{q.min():.0f},{q.max():.0f}]")

# ---- 逐通道 ratio / corr ----
ratio = np.zeros(C)
corr = np.zeros(C)
for c in range(C):
    ps = pred[c].std()
    ratio[c] = B[c].std() / ps if ps > 1e-12 else np.nan
    bv, pv = B[c].ravel(), pred[c].ravel()
    if bv.std() > 1e-12 and pv.std() > 1e-12:
        corr[c] = np.corrcoef(bv, pv)[0, 1]
    else:
        corr[c] = np.nan
ok = ~np.isnan(corr)
print(f"\n逐通道 corr: p10={np.nanpercentile(corr,10):.3f} p50={np.nanpercentile(corr,50):.3f} "
      f"p90={np.nanpercentile(corr,90):.3f}  nan(全0/常数)={int((~ok).sum())}")
print(f"逐通道 ratio: p10={np.nanpercentile(ratio,10):.3f} p50={np.nanpercentile(ratio,50):.3f} "
      f"p90={np.nanpercentile(ratio,90):.3f}")
zs = int((B.std(axis=(1, 2)) < 1e-9).sum())
print(f"board 全 0 通道: {zs}/{C}")

# 16 通道块模式
print("\n16通道块 (c0=16 布局):")
for blk in range(C // 16):
    sl = slice(blk * 16, blk * 16 + 16)
    print(f"  blk{blk} c{blk*16:3d}-{blk*16+15:3d}: corr_med={np.nanmedian(corr[sl]):+.3f} "
          f"ratio_med={np.nanmedian(ratio[sl]):.3f} "
          f"corr=[{np.nanmin(corr[sl]):+.2f},{np.nanmax(corr[sl]):+.2f}]")

# ---- 通道置换假设: board[c] vs pred[perm(c)] ----
print("\n置换假设 (平均 corr over channels):")


def perm_corr(perm):
    cs = []
    for c in range(C):
        pc = perm(c)
        bv, pv = B[c].ravel(), pred[pc].ravel()
        if bv.std() > 1e-12 and pv.std() > 1e-12:
            cs.append(np.corrcoef(bv, pv)[0, 1])
    return float(np.mean(cs)) if cs else float("nan")


C1 = C // 16
hyps = {
    "identity": lambda c: c,
    "c0<->c1 (fracz T)": lambda c: (c % 16) * C1 + c // 16,
    "c1rev": lambda c: (C1 - 1 - c // 16) * 16 + c % 16,
    "c0rev": lambda c: (c // 16) * 16 + (15 - c % 16),
    "rev128": lambda c: C - 1 - c,
}
for nm, p in hyps.items():
    print(f"  {nm:20s}: mean corr = {perm_corr(p):+.4f}")

# ---- 空间置换: H<->W 转置 ----
ct = []
for c in range(C):
    bv, pv = B[c].T.ravel(), pred[c].ravel()
    if bv.std() > 1e-12 and pv.std() > 1e-12:
        ct.append(np.corrcoef(bv, pv)[0, 1])
print(f"  {'H<->W 转置':20s}: mean corr = {np.mean(ct):+.4f}")

# ---- S 与 2^k 备选: 全局最优逐通道 scale (board = acc * k_c) ----
kc = np.zeros(C)
for c in range(C):
    d = (acc[c] ** 2).sum()
    kc[c] = (B[c] * acc[c]).sum() / d if d > 1e-9 else np.nan
rel = kc / S_f32
print(f"\n逐通道最优 scale/S_f32: p10={np.nanpercentile(rel,10):.3f} "
      f"p50={np.nanpercentile(rel,50):.3f} p90={np.nanpercentile(rel,90):.3f}")
print(f"log2 分布: {np.nanpercentile(np.log2(rel), [10,50,90]).round(2)}")
