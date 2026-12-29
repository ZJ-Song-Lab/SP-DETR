# -*- coding: utf-8 -*-
"""全图审计 int8 图所有 LayerNormalization 分解的 N 除数是否正确。

方法: 每个 *_LayerNormalization_N initializer 对应一组分解节点:
  {P}_sum (ReduceSum, axes) -> {P}_mean (Div, /_N) -> {P}_d (Sub)
  {P}_d2 (Mul) -> {P}_sum2 (ReduceSum) -> {P}_var (Div, /_N)
  {P}_ve (Add eps) -> {P}_std (Sqrt) -> {P}_dn (Div)
  {P}_gs (Mul x weight) -> {P}_y (Add bias)
归一化长度应为 weight 的元素数. 报告 N != len(weight) 的 LN.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"

m = onnx.load(str(SRC))
g = m.graph
iq = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {o: n for n in g.node for o in n.output if o}
vis = {v.name: v for v in g.value_info}

n_names = sorted(n for n in iq if n.endswith("LayerNormalization_N"))
print(f"共 {len(n_names)} 个 LN 分解 (按 _N initializer)\n")
print(f"{'N':>7} {'w_len':>6} {'axes':>6}  {'x_shape(末维)':>10}  ok  name")
bad = []
for nn in n_names:
    P = nn[: -len("LayerNormalization_N")]
    N = float(np.ravel(iq[nn])[0])
    # weight: {P}_gs 是 Mul(dn, w) -> 找非 _dn 输入
    gs = prod.get(P + "LayerNormalization_gs")
    w_len = None
    if gs is not None:
        for i in gs.input:
            if not i.endswith("_LayerNormalization_dn") and i in iq:
                w_len = int(np.size(iq[i]))
                break
    # axes 与输入 shape
    sm = prod.get(P + "LayerNormalization_sum")
    axes = None
    xlast = None
    if sm is not None:
        axes = next((list(a.ints) for a in sm.attribute if a.name == "axes"), None)
        xin = sm.input[0]
        if xin in vis:
            shape = [d.dim_value for d in vis[xin].type.tensor_type.shape.dim]
            if shape and shape[-1] > 0:
                xlast = shape[-1]
    ok = (w_len is not None and abs(N - w_len) < 0.5) or (xlast is not None and abs(N - xlast) < 0.5)
    flag = "OK " if ok else "** BAD **"
    if not ok:
        bad.append((P, N, w_len, axes, xlast))
    print(f"{N:>7.0f} {str(w_len):>6} {str(axes):>6} {str(xlast):>10}  {flag}  {P}")

print()
if bad:
    print(f"*** {len(bad)} 个 LN 的 N 除数错误 ***")
    for P, N, wl, ax, xl in bad:
        print(f"  {P}: N={N} weight_len={wl} axes={ax} x_last={xl}")
else:
    print("全部 LN 分解 N 正常")
