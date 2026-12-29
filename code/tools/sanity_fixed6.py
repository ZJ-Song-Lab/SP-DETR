# -*- coding: utf-8 -*-
"""fixed6 本地 sanity: 与 fixed4 同图输出对比 (本地无 bug, 差异应仅为量化噪声)."""
from pathlib import Path
import numpy as np
import onnxruntime as ort

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
x = np.load(RUNS / "dump_input_000011.npy")

res = {}
for tag in ("fixed4", "fixed6"):
    import onnx
    mp_ = str(RUNS / f"rfdetr-nano-s13-gt-int8ms-{tag}.onnx")
    mo = onnx.load(mp_)
    for n in mo.graph.node:
        if n.op_type == "Reshape":
            del n.attribute[:]
    tmp = mp_.replace(".onnx", "_sanity_tmp.onnx")
    onnx.save(mo, tmp)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(tmp, so,
                             providers=["CPUExecutionProvider"])
    outs = s.run(None, {s.get_inputs()[0].name: x})
    res[tag] = {o.name: a for o, a in zip(s.get_outputs(), outs)}
    print(f"{tag}: outputs={[o.name for o in s.get_outputs()]}, shapes={[a.shape for a in outs]}")

k4, k6 = res["fixed4"], res["fixed6"]
for k in k4:
    a, b = k4[k], k6[k]
    if a.shape == b.shape and a.dtype.kind == "f":
        rel = np.abs(a - b).max()
        print(f"  {k[:60]:60s} max|Δ|={rel:.6g}  corr={np.corrcoef(a.ravel(), b.ravel())[0,1]:.6f}")
