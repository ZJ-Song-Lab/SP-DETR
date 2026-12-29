# -*- coding: utf-8 -*-
"""理想 PTQ 激活量化仿真: fp32 图 + 76 个 AscendQuant 位置插入 fake-quant。

仿真 "PTQ 想要的数学效果": Xq = (clip(round(X*sa)+offa, -128, 127) - offa) / sa
权重保持 fp32。若输出正常 -> sa/offa 参数无害, 崩坏在图编码(W_q/bias_q/S)或 ATC;
若输出崩 -> 校准参数本身有害。
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
m8 = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms.onnx"))
m0 = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
g8, g0 = m8.graph, m0.graph

fp_names = {o for n in g0.node for o in n.output if o}


def fp_name(nm):
    for cand in (nm, nm + "_output_0", nm.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


# 收集 Quant 位置
qs = []
for n in g8.node:
    if n.op_type != "AscendQuant":
        continue
    attrs = {}
    for a in n.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = a.f
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
    qs.append((n.input[0], attrs.get("scale"), attrs.get("offset", 0.0)))
print(f"AscendQuant: {len(qs)}")

# 映射到 fp32 图并去重（多个 Quant 可能同 X）
seen, inserts = set(), []
miss = 0
for X, sa, offa in qs:
    fn = fp_name(X)
    if fn is None:
        miss += 1
        continue
    if fn in seen:
        continue
    seen.add(fn)
    inserts.append((fn, sa, offa))
print(f"映射成功 {len(inserts)} (唯一 X), 未匹配 {miss}")

# 在 fp32 图插入 fake-quant: 消费 fn 的节点输入改为 fq 版本
new_nodes, new_inits = [], []
for fn, sa, offa in inserts:
    b = fn.replace("/", "_")[-80:] + "_fq"
    sa_n, off_n, lo_n, hi_n = b + "_sa", b + "_off", b + "_lo", b + "_hi"
    new_inits += [
        numpy_helper.from_array(np.array(sa, np.float32), sa_n),
        numpy_helper.from_array(np.array(offa, np.float32), off_n),
        numpy_helper.from_array(np.array(-128.0, np.float32), lo_n),
        numpy_helper.from_array(np.array(127.0, np.float32), hi_n),
    ]
    out = fn + "__fq"
    # q = clip(round(X*sa) + offa, -128, 127); Xq = (q - offa)/sa
    new_nodes += [
        helper.make_node("Mul", [fn, sa_n], [b + "_m"], name=b + "_m"),
        helper.make_node("Round", [b + "_m"], [b + "_r"], name=b + "_r"),
        helper.make_node("Add", [b + "_r", off_n], [b + "_a"], name=b + "_a"),
        helper.make_node("Clip", [b + "_a", lo_n, hi_n], [b + "_c"], name=b + "_c"),
        helper.make_node("Sub", [b + "_c", off_n], [b + "_s"], name=b + "_s"),
        helper.make_node("Div", [b + "_s", sa_n], [out], name=b + "_d"),
    ]
    # 替换消费者
    for n in g0.node:
        for i, t in enumerate(n.input):
            if t == fn:
                n.input[i] = out

# 重排节点: 保持拓扑（新节点插在被替换张量的生产者之后即可, ORT 不严格要求,
# 但 onnx.checker 需要 topo 序——简单做法: 按原顺序重排）
# 收集所有新节点依赖, 采用: 原节点流中, 首次需要 out 的位置前插入
final_nodes = []
emitted = set()
insert_map = {}
for fn, sa, offa in inserts:
    out = fn + "__fq"
    b = fn.replace("/", "_")[-80:] + "_fq"
    insert_map[out] = [n for n in new_nodes if n.name.startswith(b + "_")]
for n in g0.node:
    needs = [t for t in n.input if t in insert_map and t not in emitted]
    for t in needs:
        final_nodes.extend(insert_map[t])
        emitted.add(t)
    final_nodes.append(n)
# 兜底: 未发射的(无消费者?) 追加
for t, ns in insert_map.items():
    if t not in emitted:
        final_nodes.extend(ns)
        emitted.add(t)
del g0.node[:]
g0.node.extend(final_nodes)
g0.initializer.extend(new_inits)

OUT = RUNS / "rfdetr-nano-s13-gt-idealact.onnx"
onnx.save(m0, str(OUT))
print(f"saved {OUT.name}, nodes={len(g0.node)}")

# 前向对比
x = np.load(RUNS / "dump_input_000011.npy")
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s1 = ort.InferenceSession(str(OUT), so, providers=["CPUExecutionProvider"])
m_ref = onnx.load(str(RUNS / "rfdetr-nano-s13-gathertok.onnx"))
s0 = ort.InferenceSession(m_ref.SerializeToString(), so, providers=["CPUExecutionProvider"])
o1 = s1.run(None, {s1.get_inputs()[0].name: x})
o0 = s0.run(None, {s0.get_inputs()[0].name: x})
for tag, arrs in (("ideal-act", o1), ("fp32", o0)):
    lab = np.asarray(arrs[-1], np.float64)[0]
    sig = 1 / (1 + np.exp(-np.clip(lab, -88, 88)))
    det = np.asarray(arrs[0], np.float64)
    print(f"  [{tag}] dets[min,max]=[{det.min():.4f},{det.max():.4f}] "
          f"labels[min,max]=[{lab.min():.4f},{lab.max():.4f}] "
          f"sig_col0_max={sig[:, 0].max():.4f}")
d = np.abs(np.asarray(o1[-1], np.float64) - np.asarray(o0[-1], np.float64))
print(f"  labels ideal-vs-fp32: max_abs={d.max():.4f}")
print("板上 INT8 OM 参考: labels max=-2.85, sig_col0 max=0.055")
