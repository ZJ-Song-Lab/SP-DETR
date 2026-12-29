# -*- coding: utf-8 -*-
"""理想 INT8 全链仿真: 在 fp32 图上模拟全部量化误差(激活 + 权重), bias/scale 用精确值。

对每个 int8 图中被量化的 MatMul/Gemm/Conv:
  - 输入 X  -> Xhat = (Clip(Round(X*sa)+offa, -128, 127) - offa) / sa
  - 权重 W  -> What = round(W * sw) / sw   (Conv: per-channel)
  - bias 保持 fp32, 输出精确
若该仿真正常(对照 fp32 tap), 则量化误差无罪, 问题锁定 bias_q 编码 / S 编码 / ATC 实现。

产出: runs/onnx/sim_ideal_full_000011.npz  (key = tap 名)
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"   # int8 图(元数据源)
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"  # fp32 图(仿真载体)
TAPS = RUNS / "tap_meta.json"

# ---------- 读 int8 图: 量化节点元数据 + 权重 ----------
mq = onnx.load(str(SRC))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qproducer = {}
for n in gq.node:
    for o in n.output:
        if o:
            qproducer[o] = n

# fp32 图同名节点的权重 (按节点名配对)
mfp = onnx.load(str(FP32))
gfp = mfp.graph
fp_node_by_name = {n.name: n for n in gfp.node if n.name}

targets = []  # (fp节点名, op, sa, offa, q_weight_init_name)
for n in gq.node:
    if n.op_type not in ("MatMul", "Gemm", "Conv"):
        continue
    if n.input[1] not in qinit or qinit[n.input[1]].dtype not in (np.int8,):
        continue
    # 找它上游的 AscendQuant
    q = qproducer.get(n.input[0])
    if q is None or q.op_type != "AscendQuant":
        continue
    sa, offa = None, 0.0
    for a in q.attribute:
        if a.name == "scale" and a.type == onnx.AttributeProto.FLOAT:
            sa = a.f
        elif a.name == "offset" and a.type == onnx.AttributeProto.FLOAT:
            offa = a.f
    if sa is None:
        continue
    targets.append((n.name, n.op_type, sa, offa, n.input[1]))
print(f"量化计算节点: {len(targets)}")

# ---------- 在 fp32 图上改写 ----------
fp_init = {i.name: i for i in gfp.initializer}
fp_init_arr = {k: numpy_helper.to_array(v) for k, v in fp_init.items()}


changed = 0


def insert_act_quant(g, x_name, sa, offa, prefix):
    """返回 Xhat 的名字; 附加节点与 initializer 到 g。"""
    a1 = f"{prefix}_mul_sa"
    a2 = f"{prefix}_round"
    a3 = f"{prefix}_add_off"
    a4 = f"{prefix}_clip"
    a5 = f"{prefix}_sub_off"
    a6 = f"{prefix}_div_sa"
    lo = f"{prefix}_lo"
    hi = f"{prefix}_hi"
    offc = f"{prefix}_offc"
    sac = f"{prefix}_sac"
    g.node.extend([
        helper.make_node("Mul", [x_name, sac], [a1]),
        helper.make_node("Round", [a1], [a2]),
        helper.make_node("Add", [a2, offc], [a3]),
        helper.make_node("Clip", [a3, lo, hi], [a4]),
        helper.make_node("Sub", [a4, offc], [a5]),
        helper.make_node("Div", [a5, sac], [a6]),
    ])
    g.initializer.extend([
        numpy_helper.from_array(np.float32(sa), sac),
        numpy_helper.from_array(np.float32(offa), offc),
        numpy_helper.from_array(np.float32(-128.0), lo),
        numpy_helper.from_array(np.float32(127.0), hi),
    ])
    return a6


changed = 0
for fname, op, sa, offa, qw_name in targets:
    n_fp = fp_node_by_name.get(fname)
    if n_fp is None:
        continue
    w_fp_name = n_fp.input[1]
    if w_fp_name not in fp_init_arr:
        continue
    Wq = qinit[qw_name].astype(np.float64)
    W = fp_init_arr[w_fp_name]
    if op == "Conv":
        # per-channel: W (O,I,kh,kw), Wq 同形
        Wf = W.astype(np.float64)
        m = (np.abs(Wf) > 1e-12) & (np.abs(Wq) > 0)
        sw = np.ones(W.shape[0])
        for c in range(W.shape[0]):
            mc = m[c]
            sw[c] = np.median(Wq[c][mc] / Wf[c][mc]) if mc.any() else 1.0
        Wsim = np.round(Wf * sw[:, None, None, None]) / sw[:, None, None, None]
    else:
        Wf = W.astype(np.float64)
        m = (np.abs(Wf) > 1e-12) & (np.abs(Wq) > 0)
        sw = float(np.median(Wq[m] / Wf[m])) if m.any() else 1.0
        Wsim = np.round(Wf * sw) / sw
    if not np.isfinite(sw).all() or (np.size(sw) > 1 and np.any(np.asarray(sw) <= 0)) \
            or (np.size(sw) == 1 and sw <= 0):
        print(f"  [warn] {fname[:70]} sw 异常: {np.min(sw) if np.size(sw)>1 else sw}")
        sw = np.ones_like(np.asarray(sw, dtype=np.float64))
        Wsim = Wf
    # 替换权重 initializer
    for i, ii in enumerate(gfp.initializer):
        if ii.name == w_fp_name:
            gfp.initializer[i].CopyFrom(numpy_helper.from_array(
                Wsim.astype(np.float32), w_fp_name))
            break
    # 输入插激活量化模拟
    xhat = insert_act_quant(gfp, n_fp.input[0], sa, offa, fname.replace("/", "_")[:80])
    n_fp.input[0] = xhat
    changed += 1
print(f"改写 fp32 节点: {changed}/{len(targets)}")

# ---------- tap 输出 ----------
meta = json.loads(TAPS.read_text())
fp_names = {o for n in gfp.node for o in n.output if o}


def fp_name(nm_):
    for cand in (nm_, nm_ + "_output_0", nm_.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


need = {}
for t in meta["taps"]:
    fn = fp_name(t["tap"])
    if fn:
        need[t["tap"]] = fn
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in need.values():
        del gfp.value_info[i]
for fn in set(need.values()):
    gfp.output.append(helper.make_tensor_value_info(fn, onnx.TensorProto.FLOAT, None))

OUT = RUNS / "sim_ideal_full.onnx"
onnx.save(mfp, str(OUT))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(str(OUT), so, providers=["CPUExecutionProvider"])
x = np.load(RUNS / "dump_input_000011.npy")
outs = s.run(None, {s.get_inputs()[0].name: x})
val = {o.name: arr for o, arr in zip(s.get_outputs(), outs)}
save = {tap: val[fn] for tap, fn in need.items()}
np.savez(RUNS / "sim_ideal_full_000011.npz", **save)
print(f"saved sim_ideal_full_000011.npz ({len(save)} arrays)")
lbl_keys = [k for k in val if "labels" in k.lower()]
if lbl_keys:
    lbl = val[lbl_keys[0]]
    sig = 1.0 / (1.0 + np.exp(-np.clip(lbl[0].astype(np.float64), -88, 88)))
    print(f"{lbl_keys[0]} max={lbl[0].max():.4f} sig col0 max={sig[:, 0].max():.4f}")
else:
    print("输出名:", list(val)[:8])
