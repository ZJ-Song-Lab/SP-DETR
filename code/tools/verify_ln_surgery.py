# -*- coding: utf-8 -*-
"""验证 LN 图手术数值正确性：对 fp32 源跑同一手术，ORT 对比前后输出。

用法: python tools/verify_ln_surgery.py
逻辑:
    1. subprocess 调 int8ms_to11.py --src <fp32> --out <verify>（复用同一手术代码）
    2. ORT 加载 fp32 原模型与手术模型，同输入前向
    3. 逐输出对比 max_abs_diff / 相对误差
判定: max_abs_diff < 1e-3 量级 => 手术数学正确（问题在量化/ATC 侧）
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
VER = RUNS / "rfdetr-nano-s13-gt-lnverify.onnx"
INP = RUNS / "dump_input_000011.npy"

print("[1] run surgery on fp32 source (keep17: 仅分解 LN，保持 opset 17 供 ORT 对比) ...")
r = subprocess.run([sys.executable, str(HERE / "int8ms_to11.py"),
                    "--src", FP32.name, "--out", VER.name, "--keep17"])
if r.returncode != 0:
    sys.exit("手术脚本失败")

print("[2] ORT forward both models ...")
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s0 = ort.InferenceSession(str(FP32), so, providers=["CPUExecutionProvider"])
s1 = ort.InferenceSession(str(VER), so, providers=["CPUExecutionProvider"])

x = np.load(INP) if INP.exists() else \
    np.random.default_rng(0).standard_normal((1, 3, 512, 512)).astype(np.float32)
name = s0.get_inputs()[0].name
name1 = s1.get_inputs()[0].name
o0 = s0.run(None, {name: x})
o1 = s1.run(None, {name1: x})

print("[3] compare outputs ...")
for i, (a, b) in enumerate(zip(o0, o1)):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.abs(a - b)
    rel = d.max() / max(np.abs(a).max(), 1e-9)
    print(f"  out[{i}] {a.shape}: max_abs={d.max():.3e} mean_abs={d.mean():.3e} "
          f"rel={rel:.3e}")
    print(f"        orig[min,max]=[{a.min():.4f},{a.max():.4f}] "
          f"surg[min,max]=[{b.min():.4f},{b.max():.4f}]")

# 顺带看 labels 的 sigmoid 峰值（与板上 fp16 dump 的 2.45 / 0.92 对照）
lab0 = np.asarray(o0[-1], np.float64)[0]
lab1 = np.asarray(o1[-1], np.float64)[0]
sig0 = 1 / (1 + np.exp(-np.clip(lab0, -88, 88)))
sig1 = 1 / (1 + np.exp(-np.clip(lab1, -88, 88)))
print(f"  sigmoid col0 max: orig={sig0[:, 0].max():.4f} surg={sig1[:, 0].max():.4f}")
print(f"  labels max      : orig={lab0.max():.4f} surg={lab1.max():.4f}")
