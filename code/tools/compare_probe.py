# -*- coding: utf-8 -*-
"""probe dump 逐步对比: 定位错排发生的第一个节点.

probe 输出 (dump npz out_2..out_13, 按 probe_meta 顺序):
  out_2  row72 tap (cv1/conv Dequant 输出)     <- 自校验锚点
  out_3  cv1/bn Transpose (NCHW->NHWC)
  out_4  LN_d   (Sub, x-mean)
  out_5  LN_dn  (Div, d/std)
  out_6  LN_gs  (Mul, *gamma)
  out_7  LN_out (Add, +beta)
  out_8  cv1/bn Transpose_1 (NHWC->NCHW)
  out_9  cv1/act Mul (SiLU)
  out_10 Split_output_0
  out_11 Split_output_1
  out_12 m.0/cv1/bn Transpose_1
  out_13 m.0/cv1/act Mul

理想链: board row72 tap (out_74 of tap_board_fixed4) -> 标准 ONNX 算子 ORT 推理.
m.0 侧: ideal conv(Split_1) -> LN -> Transpose_1 -> act (Wq int8 + per-channel S).
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
BOARD_NPZ = RUNS / "tap_probe_fixed4_000011.npz"   # probe dump (板上)

meta = json.loads((RUNS / "probe_meta.json").read_text())
probe = meta["probe"]
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
tap_idx = {t["tap"]: i for i, t in enumerate(tmeta)}

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n
gin = {i.name for i in gq.input}


def build_subgraph(target_names):
    """从目标张量反向收集标准算子子图; AscendDequant 输出变为子图输入 (tap)."""
    seen, stack = set(), list(target_names)
    need_nodes, node_ids, tap_inputs, extra_inputs = [], set(), [], []
    while stack:
        nm = stack.pop()
        if nm in qinit or nm in seen:
            continue
        seen.add(nm)
        if nm in gin:
            extra_inputs.append(nm)
            continue
        p = qprod.get(nm)
        if p is None:
            continue
        if p.op_type == "AscendDequant":
            tap_inputs.append(nm)
            continue
        if id(p) in node_ids:      # 节点级去重 (多输出节点如 Split)
            continue
        node_ids.add(id(p))
        need_nodes.append(p)
        stack.extend(p.input)
    tap_inputs = list(dict.fromkeys(tap_inputs))
    extra_inputs = list(dict.fromkeys(extra_inputs))
    for n in need_nodes:
        if n.op_type == "Reshape":
            del n.attribute[:]
    order = {id(n): i for i, n in enumerate(gq.node)}
    need_nodes = sorted(need_nodes, key=lambda n: order[id(n)])
    inits = {i for n in need_nodes for i in n.input if i in qinit}
    sub = helper.make_graph(
        need_nodes, "sub",
        [helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None)
         for t in tap_inputs + extra_inputs],
        [helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None)
         for t in target_names],
        [i for i in gq.initializer if i.name in inits])
    m = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 11)])
    m.ir_version = 8
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"]), \
        tap_inputs, extra_inputs


def stats(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    cc = np.corrcoef(a, b)[0, 1]
    m = np.abs(a) > 1e-9
    slope = np.median(b[m] / a[m]) if m.any() else float("nan")
    return cc, np.abs(a - b).max(), slope


def pos_perm_check(ideal, board):
    """错排检测: (P, C) 归一化位置匹配. 返回 best==self 比例与 top 匹配相似度."""
    a = np.asarray(ideal, np.float64)
    b = np.asarray(board, np.float64)
    if a.ndim == 4:   # NCHW
        a = a[0].reshape(a.shape[1], -1).T
        b = b[0].reshape(b.shape[1], -1).T
    elif a.ndim == 3:  # NHWC-ish
        a = a.reshape(-1, a.shape[-1])
        b = b.reshape(-1, b.shape[-1])
    else:
        return None
    P = min(a.shape[0], 4096)
    a, b = a[:P], b[:P]
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    S = bn @ an.T
    bestp, bests = S.argmax(1), S.max(1)
    return (bestp == np.arange(P)).mean(), np.median(bests), np.percentile(bests, 90)


# ============ 主干 ideal (board row72 tap -> probe[1..9]) ============
print("== 构建主干子图 ==")
targets = probe[1:10]           # Transpose .. Split_output_1
sess, taps, extras = build_subgraph(targets)
print(f"  节点 {len(sess.get_outputs())} 输出, tap_in={len(taps)}, extra={len(extras)}")
assert len(taps) == 1 and taps[0] == probe[0], (taps, probe[0])

brd = np.load(RUNS / "tap_board_fixed4_000011.npz")
X72 = np.asarray(brd[f"out_{tap_idx[probe[0]]+2}"], dtype=np.float32)
outs = sess.run(None, {probe[0]: X72})
ideal = {t: o for t, o in zip(targets, outs)}

# ============ m.0 侧 ideal (ideal Split_1 -> ideal conv -> LN -> probe[10..11]) ============
print("== 构建 m.0 子图 + ideal conv ==")
m0_targets = probe[10:12]
m0_sess, m0_taps, m0_extras = build_subgraph(m0_targets)
assert len(m0_taps) == 1, m0_taps
m0_tap = m0_taps[0]
r73 = tmeta[73]
dq73 = qprod[r73["tap"]]
conv73 = qprod[dq73.input[0]]
qn73 = qprod[conv73.input[0]]
sa73 = next(a.f for a in qn73.attribute if a.name == "scale")
S73 = (qinit[dq73.input[1]].astype(np.uint64) & np.uint64(0xFFFFFFFF)) \
    .astype(np.uint32).view(np.float32).astype(np.float64)
W73 = qinit[conv73.input[1]].astype(np.float32)
print(f"  m.0 tap: ...{m0_tap[-50:]}")
print(f"  conv: W{W73.shape} sa={sa73:.4f} S per-ch={S73.shape}")

# ideal conv: q=clip(round(x*sa)) -> Conv(Wq) -> *S
x_in = ideal[probe[9]].astype(np.float64)      # ideal Split_output_1
q = np.clip(np.round(x_in * sa73), -128, 127).astype(np.float32)
cnv = helper.make_node("Conv", ["q", "w"], ["y"], pads=[1, 1, 1, 1],
                       kernel_shape=[3, 3], strides=[1, 1], dilations=[1, 1], group=1)
cg = helper.make_graph([cnv], "c",
                       [helper.make_tensor_value_info("q", onnx.TensorProto.FLOAT, None)],
                       [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, None)],
                       [numpy_helper.from_array(W73, "w")])
cm = helper.make_model(cg, opset_imports=[onnx.helper.make_opsetid("", 11)])
cm.ir_version = 8
cso = ort.SessionOptions()
cso.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
cs = ort.InferenceSession(cm.SerializeToString(), cso, providers=["CPUExecutionProvider"])
acc = cs.run(None, {"q": q})[0].astype(np.float64)
B_m0 = acc * S73[None, :, None, None]
m0_outs = m0_sess.run(None, {m0_tap: B_m0.astype(np.float32)})
ideal.update({t: o for t, o in zip(m0_targets, m0_outs)})

# ============ 对比 ============
if not BOARD_NPZ.exists():
    print(f"\n[!] probe dump 尚未就位: {BOARD_NPZ.name}")
    print("    ideal 重建已完成, 等板上 dump 后重跑本脚本.")
    np.savez(RUNS / "probe_ideal_000011.npz", **{k.replace("/", "_"): v for k, v in ideal.items()})
    print("    已保存 ideal 中间结果 -> probe_ideal_000011.npz")
    sys.exit(0)

pd = np.load(BOARD_NPZ)
print("\n== 逐步对比 (ideal <- board row72 tap | board = probe dump) ==")
print(f"{'out':6s} {'节点':18s} {'corr':>8s} {'maxdiff':>10s} {'slope':>7s}  结论")
labels = ["tap72(自校验)", "Transpose(NHWC)", "LN_d(Sub)", "LN_dn(Div)", "LN_gs(Mul)",
          "LN_out(Add)", "Transpose_1(NCHW)", "act(SiLU)", "Split_0", "Split_1",
          "m0.Transpose_1", "m0.act(SiLU)"]
prev_ok = True
for i, (nm, lab) in enumerate(zip(probe, labels)):
    B = np.asarray(pd[f"out_{i+2}"], dtype=np.float64)
    if i == 0:
        cc, mx, sl = stats(X72, B)     # 自校验: probe out_2 vs 原 tap dump out_74
        ok = cc > 0.995                # 探针暴露输出会轻微改变 ATC fusion, 0.995 内可接受
        tag = "OK(fusion 微漂移)" if ok else "** probe 图行为漂移! **"
        print(f"out_{i+2:<3d} {lab:18s} {cc:8.4f} {mx:10.4f} {sl:7.3f}  {tag}")
        prev_ok = ok
        continue
    cc, mx, sl = stats(ideal[nm], B)
    ok = cc > 0.999
    tag = "OK" if ok else ("** 崩 **" if prev_ok or cc < 0.99 else "污染传播")
    print(f"out_{i+2:<3d} {lab:18s} {cc:8.4f} {mx:10.4f} {sl:7.3f}  {tag}")
    if not ok and prev_ok:
        print(f"\n>>> 首崩节点: {lab} ({nm[-70:]})")
        r = pos_perm_check(ideal[nm], B)
        if r:
            print(f">>> 错排检测 (位置匹配): best==self {r[0]:.3f}, "
                  f"sim p50={r[1]:.4f} p90={r[2]:.4f} "
                  f"({'疑似空间错排' if r[2] > 0.5 and r[0] < 0.5 else '非简单空间错排'})")
    prev_ok = prev_ok and ok

# m.0 侧补充: 即便崩也输出错排检测
for i in (10, 11):
    B = np.asarray(pd[f"out_{i+2}"], dtype=np.float64)
    cc, mx, sl = stats(ideal[probe[i]], B)
    if cc < 0.99:
        r = pos_perm_check(ideal[probe[i]], B)
        if r:
            print(f"out_{i+2} 错排检测: best==self {r[0]:.3f}, sim p50={r[1]:.4f} p90={r[2]:.4f}")
