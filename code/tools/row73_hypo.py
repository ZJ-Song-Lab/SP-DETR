# -*- coding: utf-8 -*-
"""row 73 崩坏机制假设对比: acc_board 与各种 f(acc_ideal) 的 corr/R².
A) int16 wrap / clip
B) sa 缩放重算 (sa/2^k, sa*2^k)
C) kernel 截断 (部分 3x3 位置)
D) |acc| 分组行为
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


def convk(q, W, keep):
    """3x3 conv 只累加 keep 集合的 kernel 位置, pad=1."""
    if q.ndim == 4:
        q = q[0]
    C_in, H, Wd = q.shape
    qp = np.pad(q, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros((W.shape[0], H, Wd), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            if (i, j) not in keep:
                continue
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
B = np.asarray(board[f"out_{r+2}"], dtype=np.float64)[0]

Xb = rebuild(qnode.input[0], "board")
Xb = Xb[0] if Xb.ndim == 4 else Xb

q0 = np.clip(np.round(Xb.astype(np.float64) * sa), -128, 127)
acc = convk(q0, W, {(i, j) for i in range(3) for j in range(3)})
accB = np.round(B / S_f32[:, None, None])  # board 反推 acc


def report(tag, arr):
    a = arr.ravel()
    b = accB.ravel()
    cc = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")
    slope = np.median(b[np.abs(a) > 1e-6] / a[np.abs(a) > 1e-6]) if (np.abs(a) > 1e-6).any() else float("nan")
    sst = ((b - b.mean()) ** 2).sum()
    r2 = 1 - ((b - a) ** 2).sum() / sst
    print(f"  {tag:28s}: corr={cc:+.4f} slope={slope:+.4f} "
          f"std比={b.std()/max(a.std(),1e-9):.4f} R²={r2:+.2f}")


print("===== 假设对比 (acc_board vs f(acc_ideal)) =====")
report("ideal (全 3x3)", acc)
report("int16 wrap", ((acc + 32768) % 65536) - 32768)
report("int16 clip", np.clip(acc, -32768, 32767))
report("int8 wrap", ((acc + 128) % 256) - 128)
report("int8 clip", np.clip(acc, -128, 127))
report("acc/2, /4", acc / 4)
print()

print("===== sa 扫描 (板上用不同 scale 量化输入?) =====")
for k in (-3, -2, -1, 0, 1, 2):
    sa2 = sa * (2.0 ** k)
    qk = np.clip(np.round(Xb.astype(np.float64) * sa2), -128, 127)
    acck = convk(qk, W, {(i, j) for i in range(3) for j in range(3)})
    report(f"sa*2^{k}", acck)
print()

print("===== kernel 截断 =====")
report("仅中心 (1,1)", convk(q0, W, {(1, 1)}))
report("无中心 8 邻", convk(q0, W, {(i, j) for i in range(3) for j in range(3)} - {(1, 1)}))
report("无 pad 等效(内部)", convk(q0, W, {(0, 0), (0, 2), (2, 0), (2, 2)}))
print()

print("===== |acc_ideal| 分组行为 =====")
big = np.abs(acc) > 32767
print(f"|acc|>32767 点数: {big.sum()} ({big.mean()*100:.2f}%)")
if big.any():
    print(f"  这些点 acc_ideal range [{acc[big].min():.0f},{acc[big].max():.0f}]")
    print(f"  这些点 acc_board range [{accB[big].min():.0f},{accB[big].max():.0f}]")
    print(f"  这些点 corr: {np.corrcoef(acc[big], accB[big])[0,1]:.4f}")
small = np.abs(acc) <= 32767
ccs = np.corrcoef(acc[small], accB[small])[0, 1]
print(f"|acc|<=32767 点: corr={ccs:.4f} slope={np.median(accB[small]/np.where(np.abs(acc[small])>1,acc[small],1)):.4f}")

print("\n===== diff 结构 =====")
d = acc - accB
print(f"diff: p10={np.percentile(d,10):.0f} p50={np.percentile(d,50):.0f} p90={np.percentile(d,90):.0f}")
print(f"corr(diff, acc_ideal) = {np.corrcoef(d.ravel(), acc.ravel())[0,1]:.4f}")
print(f"corr(diff, |acc_ideal|) = {np.corrcoef(d.ravel(), np.abs(acc).ravel())[0,1]:.4f}")
# acc_board 的量子化步长: 相邻值差
vals = np.unique(accB.ravel())
dif = np.diff(vals)
dif = dif[dif > 0]
print(f"acc_board unique 值: {len(vals)}, 相邻差 p10={np.percentile(dif,10):.1f} p50={np.percentile(dif,50):.1f}")
