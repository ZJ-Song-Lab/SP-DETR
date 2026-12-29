# -*- coding: utf-8 -*-
"""int8ms ONNX 降 opset 17 -> 11（ATC 的 AscendQuant parser 只支持 modelslim 的 6-14 范围）。"""
import sys
sys.path.insert(0, "/root/atlas_exp/wheels39/ext")
import onnx
from onnx import helper

SRC = "/root/atlas_exp/rfdetr-nano-s13-gt-int8ms.onnx"
OUT = "/root/atlas_exp/rfdetr-nano-s13-gt-int8ms-o11.onnx"

m = onnx.load(SRC)
print("ori opset:", [(o.domain, o.version) for o in m.opset_import], "ir:", m.ir_version)
ops = sorted({n.op_type for n in m.graph.node})
print("optypes:", ops)

m2 = helper.make_model(m.graph, opset_imports=[helper.make_opsetid(domain="", version=11)])
m2.ir_version = m.ir_version          # 保留原 ir 版本，避免 ATC 不识别新版
onnx.save(m2, OUT)
print("saved", OUT)
