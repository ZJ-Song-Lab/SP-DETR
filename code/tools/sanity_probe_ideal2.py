# -*- coding: utf-8 -*-
"""sanity v2: fp32 图暴露 probe 同名输出 -> ORT -> 与 ideal 链对比."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
probe = json.loads((RUNS / "probe_meta.json").read_text())["probe"]

mfp = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
gfp = mfp.graph
existing = {o.name for o in gfp.output}
n_add = 0
for nm in probe:
    # fp32 图中名字可能带 _output_0 后缀或不带
    for cand in (nm, nm.replace("/output_0", ""), nm + "_output_0"):
        hit = [n for n in gfp.node if cand in n.output]
        if hit:
            real = next(o for o in hit[0].output if o == cand)
            if real not in existing:
                gfp.output.append(helper.make_tensor_value_info(real, onnx.TensorProto.FLOAT, None))
                existing.add(real)
                n_add += 1
            break
print(f"fp32 图新增输出 {n_add}/{len(probe)}")

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x = np.load(RUNS / "dump_input_000011.npy")
outs = s.run(None, {s.get_inputs()[0].name: x})
val = {o.name: arr for o, arr in zip(s.get_outputs(), outs)}

ideal = np.load(RUNS / "probe_ideal_000011.npz")
print("\n== ideal (起于 board row72 tap) vs fp32 全精度 ==")
for k in ideal.files:
    a = ideal[k].astype(np.float64)
    nm = k.replace("backbone_backbone.", "/backbone/backbone/").replace("_", "/")
    # 直接按探针原始名匹配
    best = None
    for p in probe:
        if p.replace("/", "_") == k:
            best = p
            break
    cand_names = [p for p in probe if p.replace("/", "_") == k]
    if not cand_names:
        continue
    orig = cand_names[0]
    hit = None
    for cand in (orig, orig.replace("/output_0", "")):
        if cand in val:
            hit = cand
            break
    if hit is None:
        print(f"  {k[-55:]}: fp32 图无此输出")
        continue
    b = np.asarray(val[hit], dtype=np.float64)
    if a.shape != b.shape:
        print(f"  {k[-55:]}: shape {a.shape} vs {b.shape} (!)")
        continue
    cc = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    print(f"  {k[-55:]}: corr={cc:.6f} maxdiff={np.abs(a-b).max():.4f}")
