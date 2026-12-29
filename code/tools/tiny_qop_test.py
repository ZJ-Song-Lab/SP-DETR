# -*- coding: utf-8 -*-
"""微型 QOperator 量化模型，用于测试 ATC 是否支持 QLinearMatMul/MatMulInteger。"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# fp32 单 MatMul 模型
w = np.random.default_rng(0).standard_normal((64, 64)).astype(np.float32)
g = helper.make_graph(
    [helper.make_node("MatMul", ["x", "w"], ["y"], name="/mm0")],
    "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64])],
    [numpy_helper.from_array(w, "w")])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
m.ir_version = 8
onnx.save(m, "runs/onnx/tiny_fp.onnx")

# QOperator 量化
import sys
sys.path.insert(0, "tools")
from quantize_int8 import _setitem_allow_new  # noqa: F401  (TensorDict patch)
from onnxruntime.quantization import (quantize_static, CalibrationDataReader,
                                      CalibrationMethod, QuantFormat, QuantType)

class R(CalibrationDataReader):
    def __init__(self):
        self.i = 0
    def get_next(self):
        if self.i >= 8:
            return None
        self.i += 1
        return {"x": np.random.default_rng(self.i).standard_normal((1, 64)).astype(np.float32)}

quantize_static("runs/onnx/tiny_fp.onnx", "runs/onnx/tiny_qop.onnx", R(),
                quant_format=QuantFormat.QOperator,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                per_channel=False, calibrate_method=CalibrationMethod.MinMax,
                op_types_to_quantize=["MatMul"])
m2 = onnx.load("runs/onnx/tiny_qop.onnx")
print("ops:", [n.op_type for n in m2.graph.node])
