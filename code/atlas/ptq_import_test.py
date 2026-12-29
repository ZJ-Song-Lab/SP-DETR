# -*- coding: utf-8 -*-
"""modelslim 导入冒烟：用板上 miniconda py3.9 + wheels39/ext 验证 PTQ 依赖链。"""
import sys
for p in ("/root/atlas_exp/wheels39/ext",
          "/usr/local/Ascend/ascend-toolkit/latest/tools"):
    sys.path.insert(0, p)

import numpy
import onnx
import onnxruntime
print("IMPORT OK", numpy.__version__, onnx.__version__, onnxruntime.__version__)

from modelslim.onnx.squant_ptq import OnnxCalibrator, QuantConfig
print("MODELSLIM OK")

# 核心计算 .so 是否真正可用（import 即触发加载）
from modelslim.onnx.squant_ptq.onnx_ptq_kia import quant_funcs_onnx, weight_transform_onnx
print("CP39 SO OK")
