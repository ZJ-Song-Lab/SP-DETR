# -*- coding: utf-8 -*-
"""混合 opset 重写：默认域 11（AscendQuant 可解析）+ 'ai.onnx'@17 域承载 17 形态 op。

依据（实测）：
- ATC 7.0.RC1 ONNX parser 按 "ai.onnx::<ver>::<op>" 精确注册
  - AscendQuant/AscendDequant：11 有 parser，17 无
  - LayerNormalization/GridSample：17 有 parser，11 无
  - Unsqueeze/Squeeze/ReduceMax/ReduceSum/Split：13+ 改了 axes/split 形态（输入 vs 属性）
- ONNX proto 允许多 domain 的 opset_import；节点按自身 domain 查版本
"""
import sys
sys.path.insert(0, "/root/atlas_exp/wheels39/ext")
import onnx
from onnx import helper

SRC = "/root/atlas_exp/rfdetr-nano-s13-gt-int8ms.onnx"
OUT = "/root/atlas_exp/rfdetr-nano-s13-gt-int8ms-hyb.onnx"

# 11 不存在、或 13+ 改形态/语义、必须保持 17 写法的 op
# Softmax：13 起才是"末轴"语义（11 为 2D 强制）——必须保 17
KEEP17 = {"GridSample", "LayerNormalization", "Unsqueeze", "Squeeze",
          "ReduceMax", "ReduceSum", "ReduceMean", "Split", "Softmax",
          "Pad", "Clip", "Where", "TopK"}

m = onnx.load(SRC)
g = m.graph
moved = 0
for n in g.node:
    if n.op_type in KEEP17:
        n.domain = "ai.onnx"
        moved += 1
print("nodes:", len(g.node), "moved to ai.onnx@17:", moved)

m2 = helper.make_model(
    g,
    opset_imports=[helper.make_opsetid("", 11),
                   helper.make_opsetid("ai.onnx", 17)])
m2.ir_version = m.ir_version
onnx.save(m2, OUT)
print("saved", OUT)
