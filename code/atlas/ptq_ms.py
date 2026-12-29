# -*- coding: utf-8 -*-
"""modelslim squant_ptq Label-Free PTQ（板上执行）。

源模型：gathertok fp32 ONNX（板上 rfdetr-nano-s13-gathertok.onnx）
校准：SSDD train 等距 100 张（本地 preprocess 后上传 calib_s13.npz）
配置：w8a8（对称权重/非对称激活）、MinMax、排除最终检测头 4 个 MatMul
      + 默认禁第一层/最后一层 —— 与本地 ORT QDQ v2 实验口径对齐
产出：AscendQuant 算子量化 ONNX（ATC 可直接转换）
"""
import sys

for p in ("/root/atlas_exp/wheels39/ext",
          "/usr/local/Ascend/ascend-toolkit/latest/tools"):
    sys.path.insert(0, p)

import numpy as np

# numpy>=1.24 移除旧别名，modelslim 导出阶段仍在用 —— 补丁
for _n, _t in (("bool", bool), ("int", int), ("float", float),
               ("complex", complex), ("object", object),
               ("str", str), ("long", int), ("unicode", str)):
    if not hasattr(np, _n):
        setattr(np, _n, _t)

from modelslim.onnx.squant_ptq import OnnxCalibrator, QuantConfig

SRC = "/root/atlas_exp/rfdetr-nano-s13-gathertok.onnx"
OUT = "/root/atlas_exp/rfdetr-nano-s13-gt-int8ms.onnx"
NPZ = "/root/atlas_exp/calib_s13.npz"

x = np.load(NPZ)["x"]  # (100,1,3,512,512)
calib_data = [list(x)]  # 单输入：一个输入位对应 N 条记录
print(f"[calib] {x.shape} dtype={x.dtype}")

cfg = QuantConfig(
    disable_names=[
        "/bbox_embed/layers.0/MatMul",
        "/bbox_embed/layers.1/MatMul",
        "/bbox_embed/layers.2/MatMul",
        "/class_embed/MatMul",
    ],
    quant_mode=0,        # Label-Free（数据集矫正）
    act_method=0,        # MinMax
    disable_first_layer=True,
    disable_last_layer=True,
)
calib = OnnxCalibrator(SRC, cfg, calib_data=calib_data)
calib.run()
calib.export_quant_onnx(OUT)
print(f"[done] {OUT}")
