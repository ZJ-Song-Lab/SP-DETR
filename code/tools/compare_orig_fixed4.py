# -*- coding: utf-8 -*-
"""对照 原始 modelslim 版 vs fixed4: bias_q / offset / scale 逐链差异."""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

m0 = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
m4 = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))


def collect(m):
    g = m.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    prod = {}
    for n in g.node:
        for o in n.output:
            if o:
                prod[o] = n
    return init, prod


i0, p0 = collect(m0)
i4, p4 = collect(m4)

# 对 26 条 offa!=0 链 + offa=0 抽查
diff_cnt = same_cnt = 0
print(f"{'row':>4s} {'offa':>7s} {'bias_q 原始→fixed4 差异':>28s}  {'S 差异':>8s} {'sa 差异':>8s}")
shown = set()
for r, t in enumerate(tmeta):
    tap = t["tap"]
    # 在两图中分别解析链
    res = []
    for init, prod in ((i0, p0), (i4, p4)):
        dq = prod.get(tap)
        if dq is None or dq.op_type != "AscendDequant":
            res.append(None)
            continue
        prev = prod.get(dq.input[0])
        if prev is None:
            res.append(None)
            continue
        if prev.op_type == "Add":
            mm = prod.get(prev.input[0])
            bias = init[prev.input[1]] if prev.input[1] in init else None
        else:
            mm, bias = prev, None
        if mm is None or mm.op_type not in ("MatMul", "Gemm", "Conv"):
            res.append(None)
            continue
        qn = prod.get(mm.input[0])
        if qn is None or qn.op_type != "AscendQuant":
            res.append(None)
            continue
        sa = next((a.f for a in qn.attribute if a.name == "scale"), None)
        offa = next((a.f for a in qn.attribute if a.name == "offset"), 0.0)
        S = init[dq.input[1]]
        res.append((sa, offa, S, bias, mm))
    if any(v is None for v in res):
        continue
    (sa0, of0, S0, b0, mm0), (sa4, of4, S4, b4, mm4) = res
    if of4 == 0.0 and r % 8 != 0:
        continue
    bias_diff = None
    if b0 is not None and b4 is not None:
        b0a, b4a = np.asarray(b0), np.asarray(b4)
        bias_diff = float(np.abs(b0a.astype(np.float64) - b4a.astype(np.float64)).max())
        if np.array_equal(b0a, b4a):
            same_cnt += 1
        else:
            diff_cnt += 1
    S_eq = np.array_equal(np.asarray(S0), np.asarray(S4))
    name = "/".join(tap.split("/")[-3:])
    bd = f"{bias_diff:.4g}" if bias_diff is not None else "n/a"
    tag = "  <<<" if (bias_diff and bias_diff > 1e-6) or not S_eq or sa0 != sa4 else ""
    if tag or r % 8 == 0 or (b0 is None or b4 is None):
        print(f"{r:4d} {of4:7.1f} {bd:>28s}  {str(S_eq):>8s} {str(sa0 == sa4):>8s}  {name}{tag}")

print(f"\nbias_q 相同链: {same_cnt}, 不同链: {diff_cnt}")

# 权重对称性检查 (fixed4): Wq vs W_fp 对照不可得, 但看 Wq 分布统计
print("\n权重 int8 分布 (对称量化则均值≈0):")
for r in (83, 85, 94, 0, 6):
    t = tmeta[r]
    dq = p4[t["tap"]]
    prev = p4[dq.input[0]]
    mm = p4[prev.input[0]] if prev.op_type == "Add" else prev
    W = np.asarray(i4[mm.input[1]])
    print(f"  row {r}: W{W.shape} dtype={W.dtype} mean={W.mean():.3f} "
          f"min={W.min():.0f} max={W.max():.0f}")
