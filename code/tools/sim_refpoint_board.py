# -*- coding: utf-8 -*-
"""板上崩坏链的精确复现: 输入全常数 (ref_point_head) 或 board tap + 常数混合
(self_attn q/k)。按图语义手算 -> 对比 board / fp32 真值, 定位 图错 vs 板执行错。
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"  # int8 图 (常数链 eval 用)
board = np.load(RUNS / "tap_board_fixed4_000011.npz")
fp32 = np.load(RUNS / "tap_fp32_000011_all.npz")

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n


def qattrs(q):
    sa = offa = None
    for a in q.attribute:
        if a.name == "scale":
            sa = a.f
        elif a.name == "offset":
            offa = a.f
    return sa, offa or 0.0


def sim_chain(tap):
    """tap=Dequant 输出名; 返回 (pred, sa, offa, S, Wq, bq, xin_name)。"""
    dq = prod[tap]
    S = inits[dq.input[1]]
    prev = prod[dq.input[0]]
    if prev.op_type == "Add":
        xacc = prev.input[0]
        bq = inits[prev.input[1]]
    else:
        xacc, bq = prev.input[0], None
    mm = prod[xacc]
    q = prod[mm.input[0]]
    sa, offa = qattrs(q)
    Wq = inits[mm.input[1]]
    return sa, offa, S, Wq, bq, q.input[0]


def rep(tag, tap, X):
    """X=Quant 输入 (精确值); 按图语义算到底并对比。"""
    sa, offa, S, Wq, bq, xin = sim_chain(tap)
    qq = np.clip(np.round(np.asarray(X, np.float64) * sa) + offa, -128, 127)
    acc = qq @ Wq.astype(np.float64)
    if bq is not None:
        acc = acc + bq.astype(np.float64)
    pred = acc * float(np.ravel(S)[0])
    b = np.asarray(board[tap], np.float64).ravel()
    f = np.asarray(fp32[tap], np.float64).ravel()
    p = pred.ravel()
    cb = np.corrcoef(b, p)[0, 1] if p.size == b.size and p.std() else np.nan
    cf = np.corrcoef(f, p)[0, 1] if p.size == f.size and p.std() else np.nan
    rb = np.abs(b - p).mean() / (np.abs(b).mean() + 1e-9)
    sb = (b * p).sum() / (p * p).sum() if p.std() else np.nan
    print(f"  {tag}")
    print(f"    sa={sa:.4g} offa={offa} S={float(np.ravel(S)[0]):.4g} X={xin[:60]}")
    print(f"    local vs board : corr={cb:+.4f} relerr={rb:.3f} board/local_scale={sb:.4g}")
    print(f"    local vs fp32  : corr={cf:+.4f}  (board vs fp32 见 compare 报告)")
    return pred


# ---------- 1. ref_point_head (输入=纯常数 Concat_8 段, int8 图内 eval) ----------
print("=" * 96)
XNAME = next(o for n in g.node if n.name and n.name.endswith("Concat_8")
             for o in n.output if o)
print(f"[ref_point_head/layers.0] 常数链 eval 目标: {XNAME}")
# 检查祖先是否全常数 (无 Dequant/图输入)
bad, todo, seen = [], [XNAME], set()
while todo:
    cur = todo.pop()
    if cur in seen:
        continue
    seen.add(cur)
    if cur in inits:
        continue
    n = prod.get(cur)
    if n is None:
        bad.append(cur)
        continue
    if n.op_type in ("AscendDequant", "AscendQuant"):
        bad.append(f"{n.op_type}:{cur}")
        continue
    todo.extend(n.input)
print(f"[ref_point_head/layers.0] 常数链检查: {'全常数 OK' if not bad else '非常数源 ' + str(bad[:3])}")

if not bad:
    # 子图 eval: 收集 XNAME 的祖先节点
    keep, todo = [], [XNAME]
    while todo:
        cur = todo.pop()
        n = prod.get(cur)
        if n is None or n in keep:
            continue
        keep.append(n)
        todo.extend(i for i in n.input if i not in inits)
    sg = helper.make_graph(keep, "constseg", [], [
        helper.make_tensor_value_info(XNAME, onnx.TensorProto.FLOAT, None)])
    sm = helper.make_model(sg, opset_imports=[helper.make_opsetid("", 14)])
    for n in sm.graph.node:  # 清 allowzero
        for a in list(n.attribute):
            if a.name == "allowzero":
                n.attribute.remove(a)
    sess = ort.InferenceSession(sm.SerializeToString(), providers=["CPUExecutionProvider"])
    X = sess.run(None, {})[0]
    print(f"  常数段 eval: {X.shape} range[{X.min():.3f},{X.max():.3f}] "
          f"rowres={np.abs(X - X.mean(-1, keepdims=True)).mean():.4g}")
    rep("layers.0", "/transformer/decoder/ref_point_head/layers.0/Add_output_0", X)
    rep("layers.1", "/transformer/decoder/ref_point_head/layers.1/Add_output_0", None) \
        if False else None
    # layers.1 输入 = ReLU(layers.0 Dequant 输出) 的 board 值 + sa2
    tap0 = "/transformer/decoder/ref_point_head/layers.0/Add_output_0"
    dq0 = prod[tap0]
    nxt = [n for n in g.node if dq0.output[0] in n.input]
    print(f"  layers.0 下游: {[(n.op_type, n.name.split('/')[-1]) for n in nxt]}")
    # 逐一下探找 layers.1 的 Quant 输入
    tap1 = "/transformer/decoder/ref_point_head/layers.1/Add_output_0"
    sa1, offa1, S1, Wq1, bq1, xin1 = sim_chain(tap1)
    print(f"  layers.1 Quant 输入: {xin1}")
    src = prod.get(xin1)
    if src is not None and src.op_type == "Relu":
        base = src.input[0]
        if base == tap0:
            X1 = np.maximum(np.asarray(board[tap0], np.float64), 0)
            rep("layers.1 (board tap0 过 ReLU)", tap1, X1)
        else:
            print(f"    Relu 输入非 tap0: {base}")
    elif src is not None:
        print(f"    输入生产者 {src.op_type} {src.name}")
