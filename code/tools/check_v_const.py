# -*- coding: utf-8 -*-
"""验证 layers.0 self_attn 的 V (Reshape_5_output_0) 是否与输入无关 (query 常量推导)。"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
VT = "/transformer/decoder/layers.0/self_attn/Reshape_5_output_0"
AT = "/transformer/decoder/layers.0/self_attn/Softmax_output_0"

m = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
g = m.graph
for nm_ in (VT, AT):
    for i in range(len(g.value_info) - 1, -1, -1):
        if g.value_info[i].name == nm_:
            del g.value_info[i]
    g.output.append(helper.make_tensor_value_info(nm_, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])

x1 = np.load(RUNS / "dump_input_000011.npy")
rng = np.random.default_rng(0)
x2 = rng.normal(0, 1, size=(1, 3, 512, 512)).astype(np.float32)

o1 = {k.name: v for k, v in zip(s.get_outputs(), s.run(None, {s.get_inputs()[0].name: x1}))}
o2 = {k.name: v for k, v in zip(s.get_outputs(), s.run(None, {s.get_inputs()[0].name: x2}))}
V1, V2 = o1[VT], o2[VT]
A1, A2 = o1[AT], o2[AT]
print(f"V(真实图) range [{V1.min():.4f},{V1.max():.4f}]")
print(f"V(随机图) range [{V2.min():.4f},{V2.max():.4f}]")
print(f"V 恒定? max|V1-V2| = {np.abs(V1 - V2).max():.6e}  "
      f"(rel {np.abs(V1 - V2).max() / (np.abs(V1).max() + 1e-9):.2e})")
print(f"attn(真实) max={A1.max():.4f}  attn(随机) max={A2.max():.4f}  "
      f"max|A1-A2|={np.abs(A1 - A2).max():.4f}  (attn 应随输入变化)")
np.save(RUNS / "v_const_layers0.npy", V1.astype(np.float32))
print("saved v_const_layers0.npy")
