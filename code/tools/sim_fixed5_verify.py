# -*- coding: utf-8 -*-
"""fixed5 决定性验证: 全链理想 int8 仿真, 两模式对照.

模式 A (int8all): fp32 图上模拟全部量化误差(激活+权重) -> 应复现 fixed4 板上崩坏
模式 B (fixed5) : 跳过 stages.0.0 段 8 个 Conv(保持纯 fp32) -> 应恢复 dets/labels

若 A 崩 B 好, 则混合精度方案成立, fixed5 值得上板.
产出: sim_int8all_000011.npz / sim_fixed5_000011.npz (key = tap 名, 含 dets/labels)
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"   # 量化元数据源
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"        # 仿真载体

mq = onnx.load(str(SRC))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qproducer = {}
for n in gq.node:
    for o in n.output:
        if o:
            qproducer[o] = n

# stages.0.0 段 8 个 tap (fixed5 保持 fp32 的节点)
metas = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]
SKIP_TAPS = {metas[r]["tap"] for r in range(72, 80)}
# 由 tap 找量化计算节点名 (Dequant <- Conv <- Quant 链)
skip_nodes = set()
for t in SKIP_TAPS:
    dq = qproducer.get(t)
    if dq is not None and dq.op_type == "AscendDequant":
        conv = qproducer.get(dq.input[0])
        if conv is not None:
            skip_nodes.add(conv.name)
print(f"fixed5 跳过量化节点: {len(skip_nodes)}")

targets = []
for n in gq.node:
    if n.op_type not in ("MatMul", "Gemm", "Conv"):
        continue
    if n.input[1] not in qinit or qinit[n.input[1]].dtype not in (np.int8,):
        continue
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


def build_sim(skip: bool, out_npz: Path):
    mfp = onnx.load(str(FP32))
    gfp = mfp.graph
    fp_node_by_name = {n.name: n for n in gfp.node if n.name}
    fp_init_arr = {i.name: numpy_helper.to_array(i) for i in gfp.initializer}

    def insert_act_quant(g, x_name, sa, offa, prefix):
        a1, a2, a3, a4, a5, a6 = (f"{prefix}_{k}" for k in "abcdef")
        lo, hi, offc, sac = (f"{prefix}_{k}" for k in ("lo", "hi", "offc", "sac"))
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

    changed = skipped = 0
    for fname, op, sa, offa, qw_name in targets:
        if skip and fname in skip_nodes:
            skipped += 1
            continue
        n_fp = fp_node_by_name.get(fname)
        if n_fp is None:
            continue
        w_fp_name = n_fp.input[1]
        if w_fp_name not in fp_init_arr:
            continue
        Wq = qinit[qw_name].astype(np.float64)
        W = fp_init_arr[w_fp_name]
        if op == "Conv":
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
        if not np.isfinite(sw).all() or np.any(np.asarray(sw) <= 0):
            print(f"  [warn] {fname[:70]} sw 异常")
            sw = np.ones_like(np.asarray(sw, dtype=np.float64))
            Wsim = Wf
        for i, ii in enumerate(gfp.initializer):
            if ii.name == w_fp_name:
                gfp.initializer[i].CopyFrom(numpy_helper.from_array(
                    Wsim.astype(np.float32), w_fp_name))
                break
        xhat = insert_act_quant(gfp, n_fp.input[0], sa, offa,
                                fname.replace("/", "_")[:80])
        n_fp.input[0] = xhat
        changed += 1

    # tap + 原输出全部暴露
    fp_names = {o for n in gfp.node for o in n.output if o}

    def fp_name(nm_):
        for cand in (nm_, nm_ + "_output_0", nm_.replace("_output_0", "")):
            if cand in fp_names:
                return cand
        return None

    need = {}
    for t in metas:
        fn = fp_name(t["tap"])
        if fn:
            need[t["tap"]] = fn
    for i in range(len(gfp.value_info) - 1, -1, -1):
        if gfp.value_info[i].name in set(need.values()) | {o.name for o in gfp.output}:
            del gfp.value_info[i]
    for fn in set(need.values()):
        gfp.output.append(helper.make_tensor_value_info(
            fn, onnx.TensorProto.FLOAT, None))

    tmp = RUNS / f"_sim_{out_npz.stem}.onnx"
    onnx.save(mfp, str(tmp))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
    x0 = np.load(RUNS / "dump_input_000011.npy")
    outs = s.run(None, {s.get_inputs()[0].name: x0})
    val = {o.name: arr for o, arr in zip(s.get_outputs(), outs)}
    save = {tap: val[fn] for tap, fn in need.items() if fn in val}
    # 原图输出 (dets/labels) 也存 (名字去歧义)
    for o in s.get_outputs():
        if o.name not in val:
            continue
        if o.name in ("dets", "labels", "out_0", "out_1") or "dets" in o.name or "labels" in o.name:
            save.setdefault(f"__out__{o.name}", val[o.name])
    np.savez(out_npz, **save)
    tmp.unlink()
    print(f"[{out_npz.stem}] 量化模拟 {changed} 跳过 {skipped}, "
          f"保存 {len(save)} tap -> {out_npz.name}")
    return val


# 模式 A: 全 int8 (对照)
valA = build_sim(skip=False, out_npz=RUNS / "sim_int8all_000011.npz")
# 模式 B: fixed5 (跳过 stages.0.0)
valB = build_sim(skip=True, out_npz=RUNS / "sim_fixed5_000011.npz")

# ---- 对比 dets/labels ----
x0 = np.load(RUNS / "dump_input_000011.npy")
mref = onnx.load(str(FP32))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sref = ort.InferenceSession(mref.SerializeToString(), so, providers=["CPUExecutionProvider"])
outs = sref.run(None, {sref.get_inputs()[0].name: x0})
ref = {o.name: arr for o, arr in zip(sref.get_outputs(), outs)}
print("\nfp32 参考输出:", {k: v.shape for k, v in ref.items()})

fp_tap = np.load(RUNS / "tap_fp32_000011_all.npz")
A = np.load(RUNS / "sim_int8all_000011.npz")
B = np.load(RUNS / "sim_fixed5_000011.npz")

print("\n==== 关键 tap corr: simA(int8all) / simB(fixed5) vs fp32 ====")
keys = ["dets", "labels"] if "dets" in ref else list(ref)[:2]
# memory / Concat_8 / enc_output 等
for k in sorted(set(A.files) & set(B.files) & set(fp_tap.files)):
    if any(s in k for s in ("Concat_8", "memory", "enc_output.0", "enc_out_class",
                            "enc_out_bbox", "stages.0.0", "cv1", "cv2")):
        a = A[k].astype(np.float64).ravel()
        b = B[k].astype(np.float64).ravel()
        f = fp_tap[k].astype(np.float64).ravel()
        ca = np.corrcoef(a, f)[0, 1] if a.size > 2 else np.nan
        cb = np.corrcoef(b, f)[0, 1] if b.size > 2 else np.nan
        print(f"  {k.split('/')[-1][:52]:54s} A={ca:8.4f}  B={cb:8.4f}")

# 最终输出对比
print("\n==== dets/labels ====")
for nm, val in (("fp32ref", ref), ("simA_int8all", valA), ("simB_fixed5", valB)):
    det = None
    lbl = None
    for k, v in val.items():
        if "dets" in k.lower() and v.ndim == 3 and v.shape[-1] == 4:
            det = v
        if "labels" in k.lower():
            lbl = v
    if det is not None:
        print(f"  {nm:14s} dets range [{det.min():8.3f}, {det.max():8.3f}]", end="")
        if lbl is not None:
            sig = 1.0 / (1.0 + np.exp(-np.clip(lbl[0].astype(np.float64), -88, 88)))
            print(f"  labels sig col0 max={sig[:, 0].max():.4f} >0.5={(sig[:, 0] > 0.5).sum()}")
        else:
            print()
