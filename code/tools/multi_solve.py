# -*- coding: utf-8 -*-
"""多图联合超定反解 row 73 板上实际权重 Wq_board.
4 图 x 1024 = 4096 方程 vs 1152 未知/通道 -> 无歧义最小二乘.
对比 Wb vs Wq: 缩放/整数性/9宫格结构; 同时验证逐通道 k_c 跨图一致性.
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

r = 73
tap = meta[r]["tap"]
dq = qprod[tap]
conv = qprod[dq.input[0]]
qnode = qprod[conv.input[0]]
sa = next(a.f for a in qnode.attribute if a.name == "scale")
S = qinit[dq.input[1]]
S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
Wq = qinit[conv.input[1]].astype(np.float64)
O, I = Wq.shape[0], Wq.shape[1]
XNAME = qnode.input[0]

# ---- 构建子图 (一次) ----
need_nodes, seen, stack = [], set(), [XNAME]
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
    [helper.make_tensor_value_info(XNAME, onnx.TensorProto.FLOAT, None)],
    [i for i in gq.initializer if i.name in inits])
msub = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
msub.ir_version = 8
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(msub.SerializeToString(), so, providers=["CPUExecutionProvider"])
print(f"子图: {len(need_nodes)} 节点, tap_inputs={len(tap_inputs)}, extra={len(extra_inputs)}")

# ---- 每图: X_mat, accB ----
IMGS = ["000011", "000019", "000021", "000031"]
H = W_ = 32
Xmats, accBs, kcs = [], [], []
for img in IMGS:
    brd = np.load(RUNS / f"tap_board_fixed4_{img}.npz")
    x0 = np.load(RUNS / f"dump_input_{img}.npy")
    feeds = {}
    for t in tap_inputs:
        idx = tap_idx.get(t)
        feeds[t] = np.asarray(brd[f"out_{idx+2}"], dtype=np.float32)
    feeds.update({t: x0 for t in extra_inputs})
    Xb = sess.run(None, feeds)[0]
    B = np.asarray(brd[f"out_{r+2}"], dtype=np.float64)[0]
    accB = B / S_f32[:, None, None]
    q = np.clip(np.round(Xb.astype(np.float64) * sa), -128, 127)
    if q.ndim == 4:
        q = q[0]
    qp = np.pad(q, ((0, 0), (1, 1), (1, 1)))
    cols = [qp[i, ki:ki+H, kj:kj+W_].ravel()
            for i in range(I) for ki in range(3) for kj in range(3)]
    X_mat = np.stack(cols, axis=1)  # (1024, 1152)
    # 理想 acc 与逐通道 k_c
    accI = np.zeros((O, H, W_))
    for ki in range(3):
        for kj in range(3):
            colidx = [i * 9 + ki * 3 + kj for i in range(I)]
            out = X_mat[:, colidx] @ Wq.reshape(O, -1)[:, colidx].T  # (1024, O)
            accI += out.T.reshape(O, H, W_)
    kc = np.array([(accB[c] * accI[c]).sum() / max((accI[c]**2).sum(), 1e-9)
                   for c in range(O)])
    kcs.append(kc)
    Xmats.append(X_mat)
    accBs.append(accB)
    cc = np.corrcoef(accI.ravel(), accB.ravel())[0, 1]
    print(f"{img}: corr(ideal, board)={cc:.4f}  k_c p50={np.median(kc):.4f}")

kcs = np.array(kcs)
print(f"\nk_c 跨图一致性: 逐通道跨图 std/mean med={np.median(kcs.std(0)/np.abs(kcs.mean(0))):.3f}")
print(f"k_c (图均值) p10={np.percentile(kcs.mean(0),10):.4f} p50={np.median(kcs.mean(0)):.4f} "
      f"p90={np.percentile(kcs.mean(0),90):.4f}")

# ---- 联合超定最小二乘 ----
X_all = np.vstack(Xmats)          # (4096, 1152)
Y_all = np.hstack([a.reshape(O, -1) for a in accBs])  # (O, 4096)
Wb, res, rk, sv = np.linalg.lstsq(X_all, Y_all.T, rcond=None)  # (1152, O)
pred = (X_all @ Wb).T  # (O, 4096)
for j, img in enumerate(IMGS):
    p = pred[:, j*1024:(j+1)*1024]
    a = accBs[j].reshape(O, -1)
    cc = np.corrcoef(p.ravel(), a.ravel())[0, 1]
    print(f"lstsq 拟合 {img}: corr={cc:.5f}  R²={1-((p-a)**2).sum()/((a-a.mean())**2).sum():.4f}")

Wb = Wb.T.reshape(O, I, 3, 3)
Wq4 = Wq.reshape(O, I, 3, 3)
print(f"\nWb: |max|={np.abs(Wb).max():.1f} (Wq |max|={np.abs(Wq).max():.0f})")
print(f"Wb 整数性 |frac|<0.25: {(np.abs(Wb-np.round(Wb))<0.25).mean()*100:.1f}%")

ratios = []
for o in range(O):
    m = np.abs(Wq4[o]) > 2
    if m.sum() > 10:
        ratios.append(np.median(Wb[o][m] / Wq4[o][m]))
ratios = np.array(ratios)
print(f"Wb/Wq 逐通道中位: p10={np.percentile(ratios,10):.4f} p50={np.percentile(ratios,50):.4f} "
      f"p90={np.percentile(ratios,90):.4f}")
cc = np.corrcoef(Wb.ravel(), Wq4.ravel())[0, 1]
print(f"corr(Wb, Wq) 全局 = {cc:.5f}")

print("\n9 宫格 (Wb/Wq 按 kernel 位置中位):")
for ki in range(3):
    row = []
    for kj in range(3):
        vals = []
        for o in range(0, O, 8):
            wq = Wq4[o, :, ki, kj]
            wb = Wb[o, :, ki, kj]
            m = np.abs(wq) > 2
            if m.sum() > 3:
                vals.append(np.median(wb[m] / wq[m]))
        row.append(f"{np.median(vals):+.3f}")
    print("   " + "  ".join(row))

np.savez(RUNS / "row73_wb_multi.npz", Wb=Wb, Wq=Wq4, kcs=kcs)
print("saved row73_wb_multi.npz")
