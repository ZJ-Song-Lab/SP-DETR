# -*- coding: utf-8 -*-
"""修复 MatMul_4 链 (layers.0 self_attn attn@V):
modelslim 把恒定 V 固化为 int8 常量, 但 offa=-128 且无 bias 节点,
-128*colsum(Wq) 的固定偏移(~77万)无法补偿 -> 板上该层输出崩坏。

修复: 整链(Quant->int8 MatMul->Dequant)替换为 fp32 MatMul(attn, V_const)。
V 恒定已验证(bit-exact), 数值=fp32 图精确值; FLOPs 占比 ~0.3%, 性能影响可忽略。
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"
OUT = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed2.onnx"
VNPY = RUNS / "v_const_layers0.npy"
MM4 = "/transformer/decoder/layers.0/self_attn/MatMul_4"

m = onnx.load(str(SRC))
g = m.graph
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

# 找链: MatMul_4 -> AscendDequant, 上游 AscendQuant
mm4 = dq = quant = None
for n in g.node:
    if n.name == MM4:
        mm4 = n
        break
assert mm4 is not None and mm4.op_type == "MatMul"
dq = None
for n in g.node:
    if n.op_type == "AscendDequant" and n.input[0] == mm4.output[0]:
        dq = n
        break
quant = prod.get(mm4.input[0])
assert dq is not None and quant is not None and quant.op_type == "AscendQuant", \
    "链结构不符"
print(f"链: {quant.name} -> {mm4.name} -> {dq.name}")
print(f"  fp 输入: {quant.input[0]}")
print(f"  输出: {dq.output[0]}")

V = np.load(VNPY)
assert V.shape == (1, 8, 300, 32), V.shape
vname = "v_const_layers0_selfattn"
new_init = numpy_helper.from_array(V.astype(np.float32), vname)
new_mm = helper.make_node("MatMul", [quant.input[0], vname], [dq.output[0]],
                          name=MM4 + "_fp32fix")
print(f"  新节点: MatMul({quant.input[0][-40:]}, {vname}) -> {dq.output[0][-40:]}")

# 替换: 删 3 个旧节点, 插 1 个新节点(放原 MatMul 位置)
idx = {id(n): i for i, n in enumerate(g.node)}
del_idx = sorted({idx[id(quant)], idx[id(mm4)], idx[id(dq)]})
pos = idx[id(mm4)]
for i in reversed(del_idx):
    del g.node[i]
g.node.insert(min(pos, len(g.node)), new_mm)

# initializer: 不删任何已有项(modelslim 留有 _x_scale 等疑似 ATC 读取的孤儿数据,
# 删除有改变 ATC 行为的风险), 仅追加 V 常量
g.initializer.append(new_init)
print("保留全部原 initializer, 追加 v_const_layers0_selfattn")

# 注: 图含 AscendQuant/Dequant 自定义算子, checker/ORT 均无法本地验证,
# 数值正确性由结构等价性保证(替换链=fp32 图原链), 最终以板上 ATC+dump 验证。
onnx.save(m, str(OUT))
print(f"saved {OUT.name}  nodes={len(g.node)}")
