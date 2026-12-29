# -*- coding: utf-8 -*-
"""全 tap 版: 所有 AscendDequant 输出都加为 graph 输出 (99 链全覆盖, 无盲区)。

产出:
  runs/onnx/rfdetr-nano-s13-gt-int8ms-fixed-ln11-tapall.onnx
  runs/onnx/tap_meta_all.json
  runs/onnx/tap_fp32_000011_all.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx")
ap.add_argument("--tag", default="")
ap.add_argument("--skip-fp32", action="store_true",
                help="跳过 fp32 前向, 复用已有 tap_fp32_000011_all.npz")
args = ap.parse_args()
SRC = RUNS / args.src
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

mfp = onnx.load(str(FP32))
gfp = mfp.graph
fp_names = {o for n in gfp.node for o in n.output if o}


def fp_name(nm):
    for cand in (nm, nm + "_output_0", nm.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


metas = []
for n in g.node:
    if n.op_type != "AscendDequant":
        continue
    prev = prod.get(n.input[0])
    calc, offa, sa, qname = None, None, None, ""
    if prev is not None and prev.op_type == "Add":
        calc = prod.get(prev.input[0]) or prod.get(prev.input[1])
    elif prev is not None:
        calc = prev
    if calc is not None:
        q = prod.get(calc.input[0])
        if q is not None and q.op_type == "AscendQuant":
            for a in q.attribute:
                if a.type == onnx.AttributeProto.FLOAT:
                    if a.name == "scale":
                        sa = a.f
                    elif a.name == "offset":
                        offa = a.f
            qname = q.name or ""
    S = None
    if n.input[1] in inits:
        a = numpy_helper.to_array(inits[n.input[1]])
        if np.size(a) == 1:
            S = float(np.ravel(a)[0])
    metas.append(dict(tap=n.output[0], op=calc.op_type if calc is not None else "?",
                      qname=qname, sa=sa, offa=offa, S=S))

print(f"Dequant 总数 {len(metas)}")
existing = {o.name for o in g.output}
n_add = 0
for t in metas:
    if t["tap"] not in existing:
        g.output.append(helper.make_tensor_value_info(t["tap"], onnx.TensorProto.FLOAT, None))
        n_add += 1
OUT = RUNS / (SRC.stem + "-tapall.onnx")
onnx.save(m, str(OUT))
print(f"saved {OUT.name}, graph outputs={len(g.output)} (新增 {n_add})")

(RUNS / f"tap_meta_all{args.tag}.json").write_text(json.dumps(
    dict(taps=metas), indent=1, ensure_ascii=False))

if args.skip_fp32:
    print("跳过 fp32 前向 (复用 tap_fp32_000011_all.npz)")
    raise SystemExit(0)

# ---- fp32 对照 ----
need = {}
for t in metas:
    fn = fp_name(t["tap"])
    if fn:
        need[t["tap"]] = fn
print(f"fp32 映射成功 {len(need)}/{len(metas)}")
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in set(need.values()):
        del gfp.value_info[i]
for fn in set(need.values()):
    gfp.output.append(helper.make_tensor_value_info(fn, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s0 = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x = np.load(RUNS / "dump_input_000011.npy")
outs = s0.run(None, {s0.get_inputs()[0].name: x})
val = {o.name: arr for o, arr in zip(s0.get_outputs(), outs)}
save = {tap: val[fn] for tap, fn in need.items() if fn in val}
np.savez(RUNS / f"tap_fp32_000011_all{args.tag}.npz", **save)
print(f"saved tap_fp32_000011_all.npz ({len(save)} arrays)")
