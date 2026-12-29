# -*- coding: utf-8 -*-
"""诊断板上仍偏掉的链: 结构提取 + 假设检验。

目标 tap (来自 compare_tap 三方对比的异常行, 排除垃圾传播的 decoder 下游):
  enc_out_bbox_embed.0/layers.1   offa=-128 有 Add, eff=7.7x
  ref_point_head/layers.1         offa=-128 有 Add, eff=24.6x
  layers.0/linear2                offa=-128 有 Add, eff=1.6x
  enc_output.0                    offa=0,  eff=0.14x
  enc_out_class_embed.0           offa=-1, eff=0.78x
  layers.0/cross_attn/value_proj  offa=0,  eff=0.32x
  layers.1/cross_attn/sampling_offsets offa=0, eff=2.2x

检验假设 (对每链):
  H1 b = (q@Wq + bq_graph)*fit        (当前图, sim 已否)
  H2 b = (q@Wq + bq_orig)*fit         (板上用了 modelslim 原始 bias)
  H3 b = (q@Wq + clip(bq,int16))*fit  (bias int16 截断)
  H4 b = q@Wq*fit                     (板上丢 bias)
  H5 per-channel S: b_c = acc_c * S_c/2^k 逐通道

X (Quant 输入 fp32 真值) 用 fp32 图前向现算 (tap npz 里只有 Dequant 输出)。
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
META = RUNS / "tap_meta.json"

TARGETS = [
    "/transformer/enc_out_bbox_embed.0/layers.1/Add_output_0",
    "/transformer/decoder/ref_point_head/layers.1/Add_output_0",
    "/transformer/decoder/layers.0/linear2/Add_output_0",
    "/transformer/enc_output.0/Add_output_0",
    "/transformer/enc_out_class_embed.0/Add_output_0",
    "/transformer/decoder/layers.0/cross_attn/value_proj/Add_output_0",
    "/transformer/decoder/layers.1/cross_attn/sampling_offsets/Add_output_0",
]

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

mfp = onnx.load(str(FP32))
gfp = mfp.graph
fp_names = {o for n in gfp.node for o in n.output if o}
fp_node = {n.name: n for n in gfp.node if n.name}


def fp_name(nm):
    for cand in (nm, nm + "_output_0", nm.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


meta = json.loads(META.read_text())
taps = meta["taps"]
board = np.load(RUNS / "tap_board_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011.npz")

tap_idx = {t["tap"]: i for i, t in enumerate(taps)}

# ---- 第一遍: 解析链 + 打印结构 ----
parsed = []
for tgt in TARGETS:
    if tgt not in tap_idx:
        print(f"!! tap 不在 meta: {tgt}")
        continue
    i = tap_idx[tgt]
    t = taps[i]
    b = np.asarray(board[f"out_{i + 2}"], dtype=np.float64)
    f = np.asarray(fp[tgt], dtype=np.float64)
    dq = prod.get(tgt)
    assert dq is not None and dq.op_type == "AscendDequant", tgt
    S = numpy_helper.to_array(inits[dq.input[1]]) if dq.input[1] in inits else None
    prev = prod.get(dq.input[0])
    calc = bq = None
    add_in2 = None
    if prev is not None and prev.op_type == "Add":
        ins = prev.input
        calc = prod.get(ins[0]) or prod.get(ins[1])
        bq = inits[ins[1]] if ins[1] in inits else (inits[ins[0]] if ins[0] in inits else None)
        add_in2 = ins[1] if ins[1] not in inits else (ins[0] if ins[0] not in inits else None)
    elif prev is not None:
        calc = prev
    q = prod.get(calc.input[0])
    sa = offa = None
    for a in q.attribute:
        if a.name == "scale":
            sa = a.f
        elif a.name == "offset":
            offa = a.f
    Wq = numpy_helper.to_array(inits[calc.input[1]])
    bq_a = numpy_helper.to_array(bq) if bq is not None else None

    print("=" * 100)
    print(f"[{tgt}]")
    print(f"  op={calc.op_type} sa={sa} offa={offa} Wq{Wq.shape} "
          f"S_shape={None if S is None else S.shape} "
          f"S[0:3]={None if S is None else np.ravel(S)[:3]}")
    if bq_a is not None:
        n_ov = int((np.abs(bq_a) > 32767).sum())
        print(f"  bq: shape={bq_a.shape} min={bq_a.min():.1f} max={bq_a.max():.1f} "
              f"absmax={np.abs(bq_a).max():.1f} (int16 ±32768, 超限元素 {n_ov}/{bq_a.size})")
    else:
        print("  bq: 无 initializer!")
    if add_in2:
        n2 = prod.get(add_in2)
        print(f"  Add 另一输入是节点: {n2.op_type if n2 else '?'} name={n2.name if n2 else add_in2}")
    fp_tap_node = None
    for n2 in gfp.node:
        if tgt in n2.output:
            fp_tap_node = n2
            break
    if fp_tap_node is not None:
        print(f"  fp32 侧 {tgt} 由 {fp_tap_node.op_type} {fp_tap_node.name} 产出, 输入: "
              f"{[i2[:50] for i2 in fp_tap_node.input]}")
    else:
        print(f"  fp32 侧无此张量 (映射可能用错了)")
    parsed.append(dict(tgt=tgt, b=b, f=f, S=S, calc=calc, q=q, sa=sa, offa=offa,
                       Wq=Wq, bq_a=bq_a))

# ---- fp32 前向取 X (Quant 输入真值) ----
need = {}
for p in parsed:
    n_fp = fp_node.get(p["calc"].name)
    xt = fp_name(n_fp.input[0]) if n_fp is not None else None
    if xt is None:
        xt = fp_name(p["q"].input[0])
    p["xt"] = xt
    if xt is not None:
        need[p["tgt"]] = xt
need_v = set(need.values())
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in need_v:
        del gfp.value_info[i]
for nm in need_v:
    if nm in fp_names:
        gfp.output.append(helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = sess.run(None, {sess.get_inputs()[0].name: x0})
val = {o.name: arr for o, arr in zip(sess.get_outputs(), outs)}
print(f"\nfp32 前向取得 {len(val)} 张量 (需要 {len(need_v)})")

# ---- 第二遍: 假设检验 ----
for p in parsed:
    tgt = p["tgt"]
    print("=" * 100)
    print(f"[{tgt}]")
    if p["xt"] is None or p["xt"] not in val:
        print("  !! 拿不到 fp32 输入, 跳过假设检验")
        continue
    X = np.asarray(val[p["xt"]], dtype=np.float64)
    sa, offa = p["sa"], p["offa"]
    if sa is None:
        print("  !! 无 sa, 跳过")
        continue
    qq = np.clip(np.round(X * sa) + (offa or 0.0), -128, 127)
    Wq = p["Wq"].astype(np.float64)
    acc_nb = qq @ Wq  # 无 bias
    Yf = p["f"].ravel()
    b_r = p["b"].ravel()
    if acc_nb.size != Yf.size:
        print(f"  !! SIZE 不匹配 a={acc_nb.size} y={Yf.size}")
        continue
    bq_a = p["bq_a"]

    def rep(tag, arr):
        arr = arr.ravel()
        if arr.size != b_r.size or arr.std() == 0:
            print(f"    {tag:<34} SIZE/STD 异常")
            return
        c = float(np.corrcoef(b_r, arr)[0, 1])
        s = float((b_r * arr).sum() / (arr * arr).sum())
        r = float(np.abs(b_r - s * arr).mean() / (np.abs(b_r).mean() + 1e-9))
        print(f"    {tag:<34} corr={c:+.4f} ls_scale={s:.6g} resid={r:.4f}")

    acc1 = acc_nb + (bq_a.astype(np.float64) if bq_a is not None else 0)
    af = acc1.ravel()
    fit = float((Yf * af).sum() / (af * af).sum())
    print(f"  假设检验 (b vs 各候选, ls_scale 应≈fit={fit:.6g}):")
    rep("H1 q@Wq+bq_graph (当前)", fit * acc1)
    if bq_a is not None:
        # 修 bias 时: bq_graph = bq_orig + (-offa)*colsum 的负? 反向还原原始
        colsum = Wq.astype(np.float64).sum(axis=0)  # (N,)
        bq_orig = bq_a.astype(np.float64) + offa * colsum  # 反向还原
        rep("H2 q@Wq+bq_orig (还原)", fit * (acc_nb + bq_orig))
        bq_c = np.clip(bq_a.astype(np.float64), -32768, 32767)
        rep("H3 q@Wq+clip(bq,int16)", fit * (acc_nb + bq_c))
        # H3b: int8 截断
        bq_c8 = np.clip(np.round(bq_a.astype(np.float64)), -128, 127)
        rep("H3b q@Wq+clip(bq,int8)", fit * (acc_nb + bq_c8))
    rep("H4 q@Wq (无 bias)", fit * acc_nb)
    # H5: per-channel S / 2^k, 逐通道最小二乘
    S = p["S"]
    if S is not None and np.size(S) > 1:
        N = p["b"].shape[-1]
        bc = p["b"].reshape(-1, N)
        ac = (acc_nb + (bq_a.astype(np.float64) if bq_a is not None else 0)).reshape(-1, N)
        sc = (bc * ac).sum(0) / (ac * ac).sum(0)
        pred = (ac * sc[None, :]).ravel()
        c = float(np.corrcoef(b_r, pred)[0, 1])
        print(f"    H5 逐通道 ls (per-channel)      corr={c:+.4f} "
              f"scale范围[{sc.min():.3g},{sc.max():.3g}] vs S范围"
              f"[{np.ravel(S).min():.3g},{np.ravel(S).max():.3g}]")
        print(f"       log2(S_c/s_c): "
              f"{np.round(np.log2(np.ravel(S)[:len(sc)] / sc), 2)[:12]}")
