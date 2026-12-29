# -*- coding: utf-8 -*-
"""生成修复 v3: fixed4 图结构 (ATC 兼容) + 回滚 25 条 bias_q 补偿 (回原始 b/S).

板上定论: Ascend310B4 忠实 V7 语义 q=clip(round(X*sa),-128,127) (忽略 offset),
原始 bias_q=b/S 在 V7 下输出 = X@W + b + 量化噪声 (数学正确);
fixed4 的 -offa*colsum 补偿是 V1 假设, 在板上成为净误差 -> mAP 0.
本脚本: 原始版与 fixed4 逐 initializer 对照, 数值不同的全部回滚为原始值.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
F0 = RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"       # 原始 modelslim (bias_q=b/S)
F4 = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"  # 手术版 (ATC 兼容, 含补偿)
F3 = RUNS / "rfdetr-nano-s13-gt-int8ms-v3.onnx"    # 输出

m0 = onnx.load(str(F0))
m4 = onnx.load(str(F4))
i0 = {i.name: numpy_helper.to_array(i) for i in m0.graph.initializer}

# fixed4 中被改动的 initializer -> 回滚为原始值
reverted = []
for idx, init in enumerate(m4.graph.initializer):
    if init.name not in i0:
        continue
    a4 = numpy_helper.to_array(init)
    a0 = i0[init.name]
    if a4.dtype == a0.dtype and a4.shape == a0.shape and np.array_equal(a4, a0):
        continue
    m4.graph.initializer[idx].CopyFrom(numpy_helper.from_array(a0, init.name))
    d = float(np.abs(a4.astype(np.float64) - a0.astype(np.float64)).max()) \
        if a4.dtype.kind == "f" or a4.dtype.kind == "i" else float("nan")
    reverted.append((init.name, str(a4.dtype), d))

print(f"回滚 {len(reverted)} 个 initializer:")
for nm, dt, d in reverted:
    print(f"  {nm[-70:]}  {dt}  maxdiff={d:.4g}")

# 验证 1: v3 与原始版全部同名 initializer 数值一致
i3 = {i.name: numpy_helper.to_array(i) for i in m4.graph.initializer}
bad = 0
for nm, a0 in i0.items():
    if nm in i3:
        a3 = i3[nm]
        if a3.dtype != a0.dtype or a3.shape != a0.shape or not np.array_equal(a3, a0):
            bad += 1
            print(f"[!] 仍不同: {nm[-60:]}")
# 原始版独有 (fixed4 手术删除/改名) 与 v3 独有 (手术新增) 只列数量
only0 = set(i0) - set(i3)
only3 = set(i3) - set(i0)
print(f"\n验证: 仍不同 {bad}; 原始独有 {len(only0)}; v3 独有(手术新增) {len(only3)}")
for nm in list(only3)[:10]:
    print(f"  v3 独有: {nm[-60:]}")

# 验证 2: 回滚项确实都是 bias_q (Add 节点第二输入, 量化域 fp32)
prod4 = {}
for n in m4.graph.node:
    for o in n.output:
        if o:
            prod4[o] = n
bias_names = set()
for nm, _a, _d in reverted:
    ok = False
    for o, n in prod4.items():
        if len(n.input) >= 2 and n.input[1] == nm and n.op_type in ("Add", "Gemm"):
            ok = True
            break
    bias_names.add(nm)
    if not ok:
        print(f"[?] 回滚项 {nm[-60:]} 未找到消费它的 Add/Gemm (可能是权重?)")

onnx.save(m4, str(F3))
print(f"\n已保存 {F3.name} ({F3.stat().st_size/1e6:.1f} MB)")
print(f"opset: {[ (op.domain or 'ai.onnx', op.version) for op in m4.opset_import ]}")
