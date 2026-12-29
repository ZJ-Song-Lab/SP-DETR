# -*- coding: utf-8 -*-
"""构造 tap 版 ONNX (多输出中间层 dump) + fp32 对照值。

tap 点 = AscendDequant 输出 (即各 int8 计算块的输出, 恢复 fp 名)。
产出:
  runs/onnx/rfdetr-nano-s13-gt-int8ms-fixed-ln11-tap.onnx  (板上 ATC + dump)
  runs/onnx/tap_fp32_000011.npz   (fp32 图同名张量前向值, 名字映射 _output_0)
  runs/onnx/tap_meta.json         (tap 名单与量化元数据)
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / (sys.argv[1] if len(sys.argv) > 1 else
              "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx")
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else "tap"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: i for i in g.initializer}
producer = {}
for n in g.node:
    for o in n.output:
        if o:
            producer[o] = n

# 收集 Dequant 链元数据
metas = []
for n in g.node:
    if n.op_type != "AscendDequant":
        continue
    prev = producer.get(n.input[0])
    calc = None
    offa = sa = None
    qname = ""
    if prev is not None and prev.op_type == "Add":
        calc = producer.get(prev.input[0]) or producer.get(prev.input[1])
    elif prev is not None:
        calc = prev
    if calc is not None:
        q = producer.get(calc.input[0])
        if q is not None and q.op_type == "AscendQuant":
            attrs = {}
            for a in q.attribute:
                if a.type == onnx.AttributeProto.FLOAT:
                    attrs[a.name] = a.f
                elif a.type == onnx.AttributeProto.INT:
                    attrs[a.name] = a.i
            sa, offa = attrs.get("scale"), attrs.get("offset", 0.0)
            qname = q.name or ""
    S = None
    if n.input[1] in inits:
        a = numpy_helper.to_array(inits[n.input[1]])
        if np.size(a) == 1:
            S = float(np.ravel(a)[0])
    metas.append(dict(tap=n.output[0], op=calc.op_type if calc is not None else "?",
                      qname=qname, sa=sa, offa=offa, S=S))

# 选 tap: 修复链(offa!=0)全部 + 其余均匀取 15 个 + Gemm 链
fixed_chains = [t for t in metas if t["offa"] not in (0.0, None)]
sym_chains = [t for t in metas if t["offa"] == 0.0]
gemm_chains = [t for t in metas if t["op"] == "Gemm"]
step = max(1, len(sym_chains) // 15)
picked = fixed_chains + gemm_chains + sym_chains[::step]
# 按 Dequant 输出名去重
seen, taps = set(), []
for t in picked:
    if t["tap"] not in seen:
        seen.add(t["tap"])
        taps.append(t)
print(f"Dequant 总数 {len(metas)}, tap 选 {len(taps)} (修复链 {len(fixed_chains)}, "
      f"Gemm {len(gemm_chains)}, 对称 {len(taps)-len(fixed_chains)-len(gemm_chains)})")

# 加 graph 输出
existing = {o.name for o in g.output}
for t in taps:
    if t["tap"] not in existing:
        g.output.append(helper.make_tensor_value_info(t["tap"], onnx.TensorProto.FLOAT, None))
OUT = RUNS / f"{SRC.stem}-{SUFFIX}.onnx"
META = RUNS / f"tap_meta_{SUFFIX}.json" if SUFFIX != "tap" else RUNS / "tap_meta.json"
onnx.save(m, str(OUT))
print(f"saved {OUT.name}, outputs={len(g.output)}")

# tap 名单
meta = dict(taps=[dict(tap=t["tap"], op=t["op"], qname=t["qname"], sa=t["sa"],
                        offa=t["offa"], S=t["S"]) for t in taps])
META.write_text(json.dumps(meta, indent=1, ensure_ascii=False))

# ---- fp32 对照 ----
m0 = onnx.load(str(FP32))
g0 = m0.graph
fp_names = {o for n in g0.node for o in n.output if o}


def fp_name(nm):
    for cand in (nm, nm + "_output_0", nm.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


need = {}
for t in taps:
    fn = fp_name(t["tap"])
    if fn:
        need[t["tap"]] = fn
print(f"fp32 映射成功 {len(need)}/{len(taps)}")
for i in range(len(g0.value_info) - 1, -1, -1):
    if g0.value_info[i].name in need.values():
        del g0.value_info[i]
for fn in set(need.values()):
    g0.output.append(helper.make_tensor_value_info(fn, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s0 = ort.InferenceSession(m0.SerializeToString(), so, providers=["CPUExecutionProvider"])
x = np.load(RUNS / "dump_input_000011.npy")
outs = s0.run(None, {s0.get_inputs()[0].name: x})
val = {o.name: arr for o, arr in zip(s0.get_outputs(), outs)}
save = {tap: val[fn] for tap, fn in need.items()}
NPZ = RUNS / (f"tap_fp32_000011_{SUFFIX}.npz" if SUFFIX != "tap"
              else "tap_fp32_000011.npz")
np.savez(NPZ, **save)
print(f"saved {NPZ.name} ({len(save)} arrays)")
