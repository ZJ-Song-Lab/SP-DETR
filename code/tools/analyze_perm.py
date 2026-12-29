# -*- coding: utf-8 -*-
"""错排模式检验: ①输入通道置换 (Wb vs Wq) ②空间位置置换 (Y_board vs Y_ideal).

若 Split_output_1 的板上数据是"通道错排" X_board[:,c]=X_ideal[:,sigma(c)],
则等效权重 Wb[:,c,:,:] = m*Wq[:,sigma(c),:,:] -> 可从 Wb 反解 sigma.
若是"空间位置置换" X_board[t,:]=X_ideal[pi(t),:],
则 Y_board[t] ~ Y_ideal 的邻域混合, 匹配度会低但部分保留.
"""
import numpy as np
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"

# ============ ① 通道置换检验 (Wb 数据) ============
d = np.load(RUNS / "row73_wb_multi.npz")
Wb, Wq = d["Wb"].astype(np.float64), d["Wq"].astype(np.float64)  # (O,I,3,3)
O, I = Wb.shape[0], Wb.shape[1]

# 展平 kernel 维: 每输入通道一个 (O*9) 维向量
Vb = Wb.transpose(1, 0, 2, 3).reshape(I, -1)   # (I, O*9)
Vq = Wq.transpose(1, 0, 2, 3).reshape(I, -1)   # (I, O*9)
# 归一化
Vb_n = Vb / (np.linalg.norm(Vb, axis=1, keepdims=True) + 1e-12)
Vq_n = Vq / (np.linalg.norm(Vq, axis=1, keepdims=True) + 1e-12)
Sim = Vb_n @ Vq_n.T                              # (I, I)
best = Sim.argmax(1)
bestsim = Sim.max(1)
print("== ① 通道置换检验 (输入通道切片 cosine 匹配) ==")
print(f"  对角(恒等)相似度: mean={np.diag(Sim).mean():.4f}")
print(f"  最佳匹配相似度: p10={np.percentile(bestsim,10):.4f} p50={np.median(bestsim):.4f} "
      f"p90={np.percentile(bestsim,90):.4f}")
print(f"  best==自身(恒等)的比例: {(best==np.arange(I)).mean():.3f}")
# sigma 是否有结构: 看 best 偏移量的分布
off = (best - np.arange(I)) % I
vals, cnts = np.unique(off, return_counts=True)
top = np.argsort(-cnts)[:8]
print(f"  偏移量 (best-c) mod {I} top8: " +
      ", ".join(f"{vals[t]}:{cnts[t]}" for t in top))

# ============ ② 空间位置置换检验 (Y 级匹配) ============
d2 = np.load(RUNS / "row73_loo_data.npz")
X_all, Y_all = d2["X_all"], d2["Y_all"]   # (4096,1152), (128,4096)
Wq_flat = d2["Wq"].astype(np.float64)
if Wq_flat.ndim == 4:
    Wq_flat = Wq_flat.reshape(Wq_flat.shape[0], -1)

n = 1024
X1 = X_all[:n]                 # 图 000011 的 im2col
Yb = Y_all[:, :n].T            # (1024, 128) board acc
Yi = (X1 @ Wq_flat.T)          # (1024, 128) 理想 acc
print("\n== ② 空间位置置换检验 (输出向量 cosine 匹配, 图000011) ==")
Yb_n = Yb / (np.linalg.norm(Yb, axis=1, keepdims=True) + 1e-12)
Yi_n = Yi / (np.linalg.norm(Yi, axis=1, keepdims=True) + 1e-12)
S = Yb_n @ Yi_n.T              # (1024, 1024)
bestp = S.argmax(1)
bests = S.max(1)
print(f"  自身位置相似度: mean={np.diag(S).mean():.4f}")
print(f"  最佳匹配: p10={np.percentile(bests,10):.4f} p50={np.median(bests):.4f} p90={np.percentile(bests,90):.4f}")
print(f"  best==自身比例: {(bestp==np.arange(n)).mean():.3f}")
hi = bests > 0.99
print(f"  相似度>0.99 的位置: {hi.sum()}/{n}")
if hi.sum() > 3:
    idxs = np.where(hi)[0][:10]
    for t in idxs:
        h, w = divmod(t, 32)
        th, tw = divmod(bestp[t], 32)
        print(f"    t={t} (h{h},w{w}) -> {bestp[t]} (h{th},w{tw}) sim={bests[t]:.4f} "
              f"dh={th-h:+d} dw={tw-w:+d}")
