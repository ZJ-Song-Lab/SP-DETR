# -*- coding: utf-8 -*-
"""从板上输出 b 反解 q_board, 判定板上 Quant/MatMul/bias/dequant 到底算了什么。

方法: 假设 b = k × (q_board @ Wq + bq), 则 q_board = (b/k - bq) @ pinv(Wq)。
  - 若板上一切正确 (k=fit, bq=bq_graph): q_board 应精确恢复 q_true=round(X·sa)+offa
  - q_board 的整数性/范围/与 q_true 的线性关系 -> 定位坏在哪一环
对每个假设 k (fit / eff 各版本) 与 bq (bq_graph / 无) 组合反解并报告。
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
acc_npz = np.load(RUNS / "faithful_acc_000011.npz")
tap_idx = {t["tap"]: i for i, t in enumerate(taps)}

# ---- 解析链 ----
parsed = []
for tgt in TARGETS:
    i = tap_idx[tgt]
    b = np.asarray(board[f"out_{i + 2}"], dtype=np.float64)
    f = np.asarray(fp[tgt], dtype=np.float64)
    dq = prod.get(tgt)
    prev = prod.get(dq.input[0])
    calc = bq = None
    if prev.op_type == "Add":
        ins = prev.input
        calc = prod.get(ins[0]) or prod.get(ins[1])
        bq = inits[ins[1]] if ins[1] in inits else (inits[ins[0]] if ins[0] in inits else None)
    else:
        calc = prev
    q = prod.get(calc.input[0])
    sa = offa = None
    for a in q.attribute:
        if a.name == "scale":
            sa = a.f
        elif a.name == "offset":
            offa = a.f
    Wq = numpy_helper.to_array(inits[calc.input[1]]).astype(np.float64)
    bq_a = numpy_helper.to_array(bq).astype(np.float64) if bq is not None else None
    n_fp = fp_node.get(calc.name)
    xt = fp_name(n_fp.input[0]) if n_fp is not None else None
    if xt is None:
        xt = fp_name(q.input[0])
    parsed.append(dict(tgt=tgt, b=b, f=f, calc=calc, q=q, sa=sa, offa=offa or 0.0,
                       Wq=Wq, bq_a=bq_a, xt=xt, square=(Wq.shape[0] == Wq.shape[1])))

# ---- fp32 前向取 X ----
need = {p["xt"] for p in parsed if p["xt"]}
need = {nm for nm in need if nm in fp_names}
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in need:
        del gfp.value_info[i]
for nm in need:
    gfp.output.append(helper.make_tensor_value_info(nm, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = sess.run(None, {sess.get_inputs()[0].name: x0})
val = {o.name: arr for o, arr in zip(sess.get_outputs(), outs)}

# ---- 逐链反解 ----
for p in parsed:
    print("=" * 100)
    print(f"[{p['tgt']}]")
    print(f"  op={p['calc'].op_type} sa={p['sa']:.4g} offa={p['offa']:.1f} "
          f"Wq{p['Wq'].shape} 方阵={p['square']} X名={p['xt']}")
    X = np.asarray(val[p["xt"]], dtype=np.float64)
    b = p["b"]
    Wq = p["Wq"]
    bq = p["bq_a"] if p["bq_a"] is not None else np.zeros(Wq.shape[1])
    q_true = np.clip(np.round(X * p["sa"]) + p["offa"], -128, 127)
    acc1 = q_true @ Wq + bq
    Yf = p["f"].ravel()
    af = acc1.ravel()
    fit = float((Yf * af).sum() / (af * af).sum())
    # 板上有效 scale (vs acc1)
    av = np.asarray(acc_npz[p["tgt"]], dtype=np.float64).ravel()
    ma = np.abs(av) > (np.abs(av).max() * 1e-3)
    eff = float(np.median(b.ravel()[ma] / av[ma]))
    print(f"  fit={fit:.6g} eff(b/acc1)={eff:.6g} eff/fit={eff / fit:+.3f} "
          f"X: shape={X.shape} mean={X.mean():.4g} std={X.std():.4g}")
    print(f"  q_true: mean={q_true.mean():.2f} std={q_true.std():.2f} "
          f"min={q_true.min():.0f} max={q_true.max():.0f}")

    if not p["square"]:
        print("  (非方阵, pinv 反解仅部分可观测, 整数性检查无效)")
    # 反解: 各 (k, bias) 假设
    for tag, k in (("fit", fit), ("eff", eff)):
        if not (np.isfinite(k) and k != 0):
            continue
        for btag, bvec in (("bq_graph", bq), ("no_bias", np.zeros_like(bq))):
            qs = ((b / k) - bvec) @ np.linalg.pinv(Wq)
            qs_r = qs.ravel()
            qt_r = q_true.ravel()
            if qs_r.size != qt_r.size:
                print(f"    [{tag}|{btag}] SIZE 不匹配 q_solved{qs.shape} q_true{q_true.shape}")
                continue
            # 整数性
            frac = np.abs(qs_r - np.round(qs_r))
            # 与 q_true 的线性关系
            A = np.stack([qt_r, np.ones_like(qt_r)], 1)
            coef, *_ = np.linalg.lstsq(A, qs_r, rcond=None)
            pred = A @ coef
            r = float(np.corrcoef(qs_r, qt_r)[0, 1])
            resid = float(np.abs(qs_r - pred).mean() / (np.abs(qs_r).mean() + 1e-9))
            print(f"    [{tag}|{btag}] 整数距离 mean={frac.mean():.3f} | "
                  f"q_solved = {coef[0]:+.4f}*q_true {coef[1]:+.2f} | corr={r:+.4f} "
                  f"lin_resid={resid:.4f} | range[{qs_r.min():.1f},{qs_r.max():.1f}]")
    # 参考: 若 q_solved = -q_true + c (互补) 会表现为 coef[0]≈-1
