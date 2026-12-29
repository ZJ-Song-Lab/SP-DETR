# -*- coding: utf-8 -*-
"""确认 opset-11 下各 op 的属性形态（axes 属性名/默认值），指导板上图手术。"""
import onnx
from onnx import defs

for op in ["Softmax", "ReduceMean", "ReduceMax", "ReduceSum",
           "Unsqueeze", "Squeeze", "Split", "LayerNormalization",
           "GridSample", "TopK", "Where", "Slice"]:
    try:
        s = defs.get_schema(op, 11, "")
    except Exception as e:
        print(f"{op}@11: NOT DEFINED")
        continue
    parts = []
    for name, a in s.attributes.items():
        dv = a.default_value  # AttributeProto
        if dv.type == dv.INT:
            parts.append(f"{name}:int default={dv.i}")
        elif dv.type == dv.INTS:
            parts.append(f"{name}:ints default={list(dv.ints)}")
        elif dv.type == 0:  # UNDEFINED => 无默认
            parts.append(f"{name}:required")
        else:
            parts.append(f"{name}:type{dv.type}")
    ins = [i.name for i in s.inputs]
    print(f"{op}@11: attrs[{'; '.join(parts)}] inputs={ins}")
print("local onnx:", onnx.__version__)
