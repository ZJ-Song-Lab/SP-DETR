# -*- coding: utf-8 -*-
"""M = Wb - m_o*Wq 的身份鉴定.

已知: Wb = m_o*Wq + M, M std=5.4 与 Wq 无关 (corr=0.01), 跨4图确定 (R²=0.993).
候选:
  A. M 低秩 (~秩1): board 输出有加性偏移 D, 被反解吸收进权重
  B. M = a * 其他 initializer: OM 权重内存错位/串线
  C. M 满秩无结构: 权重区域被随机数据污染
"""
import numpy as np
import onnx
from onnx import numpy_helper
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
d = np.load(RUNS / "row73_wb_multi.npz")
Wb, Wq, kcs = d["Wb"], d["Wq"], d["kcs"]
O, I, KH, KW = Wb.shape

m_o = np.array([np.median(Wb[o][Wq[o] != 0] / Wq[o][Wq[o] != 0]) for o in range(O)])
M = Wb - m_o[:, None, None, None] * Wq

# ---- A. 低秩检验 ----
print("== A. M 的奇异值谱 (展平 O x 1152) ==")
Mf = M.reshape(O, -1)
U, s, Vt = np.linalg.svd(Mf, full_matrices=False)
en = s ** 2 / (s ** 2).sum()
print(f"top1={en[0]*100:.1f}%  top2={en[:2].sum()*100:.1f}%  top5={en[:5].sum()*100:.1f}%  top20={en[:20].sum()*100:.1f}%")
print(f"有效秩 (归一化谱熵): {np.exp(-(en*np.log(en+1e-30)).sum()):.1f}")
print(f"singular values[:10]: {np.round(s[:10], 2)}")
print(f"singular values[-5:]: {np.round(s[-5:], 2)}")

# M 的 (o) 方向 vs (i,ki,kj) 方向哪个有结构
print(f"\nM 按输出通道 RMS: p50={np.percentile(np.sqrt((M**2).mean(axis=(1,2,3))),50):.2f} "
      f"max={np.sqrt((M**2).mean(axis=(1,2,3))).max():.2f}")
r_i = np.sqrt((M ** 2).mean(axis=(0, 2, 3)))
print(f"M 按输入通道 RMS: p50={np.percentile(r_i,50):.2f} min={r_i.min():.2f} (i={r_i.argmin()}) max={r_i.max():.2f} (i={r_i.argmax()})")
r_k = np.sqrt((M ** 2).mean(axis=(0, 1, 3)))
print(f"M 按 (ki,kj) RMS: {np.round(r_k, 2)}")

# ---- B. 与图内所有 initializer 匹配 ----
print("\n== B. M 与 fixed4 图内 initializer 的相关性 ==")
mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
Mflat = M.ravel()
Mnorm = Mflat - Mflat.mean()
Mn = np.linalg.norm(Mnorm)


def corr_to(t):
    t = np.asarray(t, dtype=np.float64).ravel()
    if t.size != M.size:
        return None
    t = t - t.mean()
    n = np.linalg.norm(t)
    if n < 1e-9:
        return None
    return float((Mnorm @ t) / (Mn * n))


best = []
for ii in mq.graph.initializer:
    arr = numpy_helper.to_array(ii)
    c = corr_to(arr)
    if c is not None and abs(c) > 0.15:
        best.append((abs(c), c, ii.name, arr.dtype, arr.shape))
best.sort(reverse=True)
for ab, c, name, dt, sh in best[:15]:
    print(f"  corr={c:+.4f}  {name[:80]}  {dt} {sh}")
if not best:
    print("  (无 |corr|>0.15 的匹配)")

# 也试其他层的 int8 权重 (尺寸不同, 取公共子块前128x1152)
print("\n-- 其他 int8 权重 (reshape/截断到 128x1152 后相关) --")
hits = []
for ii in mq.graph.initializer:
    arr = numpy_helper.to_array(ii)
    if arr.dtype != np.int8:
        continue
    a = arr.astype(np.float64)
    if a.size < M.size or a.ndim not in (2, 4):
        continue
    if a.ndim == 4:
        a = a.reshape(a.shape[0], -1)
    else:
        a = a.reshape(a.shape[0], -1) if a.shape[1] >= 1152 else None
        if a is None:
            continue
    sub = a[:128, :1152]
    if sub.shape != (128, 1152):
        continue
    c = corr_to(sub)
    if c is not None and abs(c) > 0.1:
        hits.append((abs(c), c, ii.name, arr.shape))
hits.sort(reverse=True)
for ab, c, name, sh in hits[:10]:
    print(f"  corr={c:+.4f}  {name[:80]}  {sh}")
if not hits:
    print("  (无 |corr|>0.1 的匹配)")

# ---- C. M 的格点/分布特征 ----
print("\n== C. M 数值分布 ==")
print(f"M: mean={M.mean():.4f} std={M.std():.3f} 偏度方向: P(M>0)={np.mean(M>0):.3f}")
q = np.percentile(M, [1, 5, 25, 50, 75, 95, 99])
print(f"M 分位数 [1,5,25,50,75,95,99]: {np.round(q, 2)}")
# M/0.137 整数性?
for name, sc in [("M/1.0", 1.0), ("M/0.5", 0.5), ("M/0.25", 0.25)]:
    v = M / sc
    fr = np.abs(v - np.round(v))
    print(f"  {name}: 整数残差 p50={np.percentile(fr,50):.3f}")

# ---- D. m_o 的精细结构 (为何 0.117-0.151 分散) ----
print("\n== D. m_o 与 per-channel sw/S 的关系 ==")
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n
# 找 row73 conv 与其 dequant scale
conv_name = "backbone/backbone.0/projector/stages.0/stages.0.0/m.0/cv1/Conv"
conv = next(n for n in gq.node if n.name == conv_name)
dq = qprod.get(conv.output[0])
S = qinit[dq.input[1]]
S_f32 = (S.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.float32).astype(np.float64)
# 激活 quant scale
qnode = qprod[conv.input[0]]
sa = next(a.f for a in qnode.attribute if a.name == "scale")
# fp32 原权重 (gathertok 图) 推 sw
mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
fpinit = {i.name: numpy_helper.to_array(i) for i in mfp.graph.initializer}
Wfp = fpinit.get(conv.input[1])
if Wfp is not None:
    Wf = Wfp.astype(np.float64)
    sw = np.array([np.median(Wq[o][np.abs(Wf[o]) > 1e-12] / Wf[o][np.abs(Wf[o]) > 1e-12]) for o in range(O)])
    print(f"sa={sa:.4f}")
    print(f"corr(m_o, sw)={np.corrcoef(m_o, sw)[0,1]:.4f}  corr(m_o, 1/sw)={np.corrcoef(m_o, 1/sw)[0,1]:.4f}")
    print(f"corr(m_o, S_f32)={np.corrcoef(m_o, S_f32)[0,1]:.4f}")
    # m_o*sw: 若板上权重解释 scale 是 sw_b = sw/m_o? 打印 m_o*sw 分布
    p = m_o * sw
    print(f"m_o*sw: p10={np.percentile(p,10):.4f} p50={np.percentile(p,50):.4f} p90={np.percentile(p,90):.4f}")
    p2 = m_o / S_f32 * 1e6
    print(f"m_o/S_f32*1e6: p10={np.percentile(p2,10):.3f} p50={np.percentile(p2,50):.3f} p90={np.percentile(p2,90):.3f}")
    p3 = m_o * sa
    print(f"m_o*sa: p10={np.percentile(p3,10):.4f} p50={np.percentile(p3,50):.4f} p90={np.percentile(p3,90):.4f}")
