# -*- coding: utf-8 -*-
"""Wb 结构分析: 揭示 row73 root cause 最终形态.

已知:
  board_out = conv(q, Wb) * S_f32   (R²=0.993, 4 图超定)
  Wb/Wq 逐通道 median p50=0.1373, k_c p50=0.2569, 比值 1.876 (~15/8)
  corr(Wb, Wq)=0.472, |Wb|max=79.4 vs 0.137*127=17.4

检验:
  1. 逐通道: m_o = median(Wb[o]/Wq[o]), k_c[o], 比值 k_c[o]/m_o (1.875 逐通道?)
  2. QQ/置换检验: sorted(|Wb[o]|) vs sorted(m_o*|Wq[o]|) -> Wb 是 m_o*Wq 的置换?
  3. 轴排列: (i,ki,kj) 6 种轴变换的 corr
  4. 大值元素位置分布 (输入通道 i / kernel ki,kj)
  5. Wb/m_o 的整数性 (重编码假设)
"""
import numpy as np
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
d = np.load(RUNS / "row73_wb_multi.npz")
Wb, Wq, kcs = d["Wb"], d["Wq"], d["kcs"]
O, I, KH, KW = Wb.shape
kc = kcs.mean(0)

# ---- 1. 逐通道 m_o, k_c[o], 比值 ----
m_o = np.array([np.median(Wb[o][Wq[o] != 0] / Wq[o][Wq[o] != 0]) if (Wq[o] != 0).any() else np.nan for o in range(O)])
ratio_kc_m = kc / m_o
print("== 1. 逐通道 m_o vs k_c ==")
print(f"m_o:            p10={np.nanpercentile(m_o,10):.4f} p50={np.nanpercentile(m_o,50):.4f} p90={np.nanpercentile(m_o,90):.4f}")
print(f"k_c:            p10={np.percentile(kc,10):.4f} p50={np.percentile(kc,50):.4f} p90={np.percentile(kc,90):.4f}")
print(f"k_c/m_o:        p10={np.nanpercentile(ratio_kc_m,10):.4f} p50={np.nanpercentile(ratio_kc_m,50):.4f} p90={np.nanpercentile(ratio_kc_m,90):.4f}")
print(f"corr(m_o, k_c) = {np.corrcoef(m_o, kc)[0,1]:.4f}")

# ---- 2. QQ 置换检验 (逐通道) ----
print("\n== 2. QQ 检验: Wb[o] 是 m_o*Wq[o] 的置换? ==")
qs = np.linspace(1, 99, 25)
dev_all = []
for o in range(O):
    a = np.sort(np.abs(Wb[o].ravel()))
    b = np.sort(np.abs(m_o[o] * Wq[o].ravel()))
    qa, qb = np.percentile(a, qs), np.percentile(b, qs)
    denom = np.maximum(qb, 1e-9)
    dev_all.append(qa / denom)
dev_all = np.array(dev_all)
print(f"分位数比值 |Wb|/|m*Wq|: p10={np.percentile(dev_all,10):.3f} p50={np.percentile(dev_all,50):.3f} p90={np.percentile(dev_all,90):.3f}")
# 尾部: max
mx_b = np.abs(Wb).max(axis=(1, 2, 3))
mx_q = np.array([np.abs(m_o[o] * Wq[o]).max() for o in range(O)])
print(f"逐通道 max|Wb| / max|m*Wq|: p50={np.median(mx_b / mx_q):.3f} p90={np.percentile(mx_b / mx_q, 90):.3f}")

# ---- 3. 轴排列 corr ----
print("\n== 3. 轴排列 (i,ki,kj) 6 种变换 ==")
base = np.corrcoef(Wb.ravel(), Wq.ravel())[0, 1]
print(f"原样 corr = {base:.4f}")
for perm in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
    Wt = Wq.transpose(0, 1 + perm[0], 1 + perm[1], 1 + perm[2]) if False else None
    # Wq (O, I, KH, KW) -> 交换后三维 (I,KH,KW) 的轴
    W3 = Wq.reshape(O, I, KH, KW)
    Wt = W3.transpose(0, *[1 + p for p in perm])
    c = np.corrcoef(Wb.ravel(), Wt.ravel())[0, 1]
    print(f"  perm(i,ki,kj)->{perm}: corr = {c:.4f}")

# ---- 4. 大值元素位置 ----
print("\n== 4. |Wb|>20 (超出 0.137*127=17.4) 元素分布 ==")
big = np.abs(Wb) > 20
print(f"占比: {big.mean()*100:.3f}%  ({big.sum()} 个)")
if big.sum() > 0:
    bi, bk = np.where(big.any(axis=0).any(axis=-1))[0], None
    pos = np.argwhere(big)
    ii, kki, kkj = pos[:, 1], pos[:, 2], pos[:, 3]
    print(f"输入通道 i 分布: 唯一值 {np.unique(ii)[:16]}")
    h_i = np.bincount(ii, minlength=I)
    print(f"  i 直方图(每16通道): {h_i.reshape(-1, 16).sum(1)}")
    print(f"  (ki,kj) 分布: {np.bincount(kki*3+kkj, minlength=9)}")
    # 这些位置 Wq 多大?
    print(f"  对应 |Wq|: p50={np.percentile(np.abs(Wq[big]), 50):.1f} max={np.abs(Wq[big]).max():.1f}")
    # 输出通道分布
    oo = pos[:, 0]
    print(f"  输出通道 o 分布: {len(np.unique(oo))}/{O} 个通道有大值, 每通道计数 p50={np.median(np.bincount(oo)[np.bincount(oo)>0]):.0f}")

# ---- 5. 整数性: Wb/m_o / 整数格点 ----
print("\n== 5. Wb 重编码格点检验 ==")
for name, s in [("Wb/0.1373", 0.1373), ("Wb*2", 0.5), ("Wb/2", 2.0)]:
    v = Wb / s
    fr = np.abs(v - np.round(v))
    print(f"  {name}: 整数性残差 p50={np.percentile(fr, 50):.3f} p90={np.percentile(fr, 90):.3f}")
# Wb 与 0.137*Wq 的逐元素残差结构
resid = Wb - m_o[:, None, None, None] * Wq
print(f"\n残差 Wb - m*Wq: std={resid.std():.3f} vs Wb std={Wb.std():.3f}")
print(f"corr(Wb, m*Wq) = {np.corrcoef(Wb.ravel(), (m_o[:,None,None,None]*Wq).ravel())[0,1]:.4f}")
# 残差是否与特定输入通道关联
ri = np.sqrt((resid ** 2).mean(axis=(0, 2, 3)))
print(f"残差按输入通道 RMS: p50={np.percentile(ri,50):.2f} max={ri.max():.2f} (i={ri.argmax()})")
rk = np.sqrt((resid ** 2).mean(axis=(0, 1, 3)))
print(f"残差按 (ki,kj) RMS: {np.round(rk, 2)}")
# 残差自身与 Wq 其他位置的相关: 残差是否 = alpha*(Wq 的另一排列)?
print(f"corr(resid, Wq) = {np.corrcoef(resid.ravel(), Wq.ravel())[0,1]:.4f}")

# ---- 6. 逐通道深入的 QQ: 每通道看 max 和分位形状 ----
print("\n== 6. Wb[o] 与 m*Wq[o] 的逐元素比 (同位置) vs 排序后比 (置换) ==")
same_pos = []
perm_pos = []
for o in range(O):
    a, b = Wb[o].ravel(), (m_o[o] * Wq[o]).ravel()
    m = np.abs(b) > 0.5
    if m.sum() > 100:
        same_pos.append(np.median(a[m] / b[m]))
        perm_pos.append(np.median(np.sort(a) / np.sort(b)))
print(f"同位置逐元素比 p50: {np.median(same_pos):.4f} (若≈1: 纯缩放)")
print(f"排序后逐元素比 p50: {np.median(perm_pos):.4f} (若≈1 且同位置≠1: 置换)")
