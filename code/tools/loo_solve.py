# -*- coding: utf-8 -*-
"""LOO 交叉验证: M = Wb - m*Wq 是真实板上成分还是反解伪影?

若 M 真实: 留出图 R² 仍 ~0.99, M 跨折 corr~1
若 M 伪影 (X 有效秩不足): 留出图 R² 掉到纯缩放水平, M 跨折 corr~0
同时保存 X_all/Y_all 供后续快速实验.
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

IMGS = ["000011", "000019", "000021", "000031"]
H = W_ = 32
Xmats, accBs = [], []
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
    Xmats.append(np.stack(cols, axis=1))
    accBs.append(accB)

X_all = np.vstack(Xmats).astype(np.float64)          # (4096, 1152)
Y_all = np.hstack([a.reshape(O, -1) for a in accBs])  # (O, 4096)
np.savez(RUNS / "row73_loo_data.npz", X_all=X_all, Y_all=Y_all,
         Wq=Wq.reshape(O, -1), S=S_f32, sa=sa)
print(f"X_all {X_all.shape}, Y_all {Y_all.shape} -> row73_loo_data.npz")

# ---- X_all 有效秩 ----
sv = np.linalg.svd(X_all, compute_uv=False)
en = sv ** 2 / (sv ** 2).sum()
print(f"\nX_all 奇异谱: top1={en[0]*100:.1f}% top10={en[:10].sum()*100:.1f}% "
      f"top100={en[:100].sum()*100:.1f}% top500={en[:500].sum()*100:.1f}%")
print(f"X_all 数值秩 (sv>max*1e-10): {(sv > sv[0]*1e-10).sum()}, 条件数={sv[0]/sv[-1]:.1f}")
print(f"小奇异值 tail (1050-1151): {sv[1050]:.3e}..{sv[-1]:.3e}  vs top={sv[0]:.1f}")

# ---- 纯缩放基线 (m 用全体通道中位) ----
Wqf = Wq.reshape(O, -1)
d = np.load(RUNS / "row73_wb_multi.npz")
m_full = np.array([np.median(d["Wb"][o][d["Wq"][o] != 0] / d["Wq"][o][d["Wq"][o] != 0])
                   for o in range(O)])
Wscal = (m_full[:, None] * Wqf)  # (O, 1152)

# ---- LOO ----
print("\n== LOO: 3图训练 -> 留出图测试 ==")
Ms = []
for k in range(4):
    tr = [j for j in range(4) if j != k]
    Xtr = np.vstack([Xmats[j] for j in tr])
    Ytr = np.hstack([accBs[j].reshape(O, -1) for a_j, j in enumerate(tr)])
    Wf, *_ = np.linalg.lstsq(Xtr, Ytr.T, rcond=None)  # (1152, O)
    Wf = Wf.T  # (O, 1152)
    m_k = np.array([np.median(Wf[o][Wqf[o] != 0] / Wqf[o][Wqf[o] != 0]) for o in range(O)])
    M_k = Wf - m_k[:, None] * Wqf
    Ms.append(M_k)
    # 留出图测试
    Xt, Yt = Xmats[k], accBs[k].reshape(O, -1)
    p_full = Wf @ Xt.T  # (O, 1024)
    p_sc = Wscal @ Xt.T
    r2f = 1 - ((Yt - p_full) ** 2).sum() / ((Yt - Yt.mean()) ** 2).sum()
    r2s = 1 - ((Yt - p_sc) ** 2).sum() / ((Yt - Yt.mean()) ** 2).sum()
    # M-only 预测残差项
    pM = (Wf - Wscal) @ Xt.T
    print(f"  留出{IMGS[k]}: R²(3图解)={r2f:.4f}  R²(纯缩放m*Wq)={r2s:.4f}  "
          f"m_k p50={np.median(m_k):.4f}  |M_k| std={M_k.std():.2f}")

# ---- M 跨折一致性 ----
print("\n== M 跨折一致性 ==")
for a in range(4):
    for b in range(a + 1, 4):
        c = np.corrcoef(Ms[a].ravel(), Ms[b].ravel())[0, 1]
        print(f"  corr(M_{a}, M_{b}) = {c:+.4f}")
Mfull = d["Wb"].reshape(O, -1) - Wscal
for a in range(4):
    c = np.corrcoef(Ms[a].ravel(), Mfull.ravel())[0, 1]
    print(f"  corr(M_{a}, M_full) = {c:+.4f}")
