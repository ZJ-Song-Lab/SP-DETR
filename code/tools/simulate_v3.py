# -*- coding: utf-8 -*-
"""v3 冒烟: v3(回滚 bias) 与 fixed4 的 V7 整图模拟最终输出对照 (000011 输入).

板上 fixed4: labels logits max -3.89 -> sigmoid max 0.02 -> 0 检测.
v3 预期: sigmoid 出现 >0.3 船分数 (000011 板上 fp16 检出 3 船).
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
x0 = np.load(RUNS / "dump_input_000011.npy")


def decode_S(v):
    v = np.asarray(v)
    if v.dtype in (np.int64, np.uint64):
        return (v.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) \
            .view(np.float32).reshape(-1)[0].astype(np.float32)
    return np.float32(np.ravel(v)[0])


def build_sim(path):
    mq = onnx.load(str(path))
    g = mq.graph
    qinit = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    new_nodes, new_inits = [], list(g.initializer)
    init_names = {i.name for i in g.initializer}

    def add_init(arr, base):
        nm, k = base, 0
        while nm in init_names:
            nm, k = f"{base}_{k}", k + 1
        init_names.add(nm)
        new_inits.append(numpy_helper.from_array(arr, nm))
        return nm

    cmin = add_init(np.float32(-128.0), "clip_min")
    cmax = add_init(np.float32(127.0), "clip_max")
    for n in g.node:
        t = n.op_type
        if t == "AscendQuant":
            sa = next(a.f for a in n.attribute if a.name == "scale")
            X, out, base = n.input[0], n.output[0], (n.name or "q")
            sa_n = add_init(np.float32(sa), base + "_sa")
            m1 = helper.make_node("Mul", [X, sa_n], [out + "_m"])
            r1 = helper.make_node("Round", [out + "_m"], [out + "_r"])
            cl = helper.make_node("Clip", [out + "_r", cmin, cmax], [out])
            new_nodes.extend([m1, r1, cl])
        elif t == "AscendDequant":
            acc, out, base = n.input[0], n.output[0], (n.name or "dq")
            S_n = add_init(np.float32(decode_S(qinit[n.input[1]])), base + "_S")
            new_nodes.append(helper.make_node("Mul", [acc, S_n], [out]))
        elif t == "Unsqueeze" and len(n.input) == 1:
            axes = list(next(a.ints for a in n.attribute if a.name == "axes"))
            ax = add_init(np.array(axes, dtype=np.int64), (n.name or "u") + "_ax")
            new_nodes.append(helper.make_node("Unsqueeze", [n.input[0], ax],
                                              list(n.output), n.name))
        elif t == "ReduceSum" and len(n.input) == 1:
            axes, keepdims = None, 1
            for a in n.attribute:
                if a.name == "axes":
                    axes = list(a.ints)
                elif a.name == "keepdims":
                    keepdims = a.i
            ax = add_init(np.array(axes, dtype=np.int64), (n.name or "rs") + "_ax")
            new_nodes.append(helper.make_node("ReduceSum", [n.input[0], ax],
                                              list(n.output), n.name,
                                              keepdims=keepdims, noop_with_empty_axes=0))
        elif t == "Split" and len(n.input) == 1 and any(a.name == "split" for a in n.attribute):
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            splits = list(next(a.ints for a in n.attribute if a.name == "split"))
            sp = add_init(np.array(splits, dtype=np.int64), (n.name or "sp") + "_v")
            new_nodes.append(helper.make_node("Split", [n.input[0], sp],
                                              list(n.output), n.name, axis=axis))
        elif t == "GridSample":
            new_nodes.append(helper.make_node("GridSample", list(n.input), list(n.output),
                                              n.name, mode="bilinear",
                                              padding_mode="zeros", align_corners=0))
        else:
            new_nodes.append(n)

    arith = {"Add", "Mul", "Sub", "Div", "MatMul", "Gemm", "Conv"}
    conv_names = {ip for n in new_nodes if n.op_type in arith for ip in n.input if ip}
    fixed = []
    for i in new_inits:
        if i.name in conv_names and i.data_type in (
                onnx.TensorProto.INT8, onnx.TensorProto.INT32, onnx.TensorProto.UINT8,
                onnx.TensorProto.INT64, onnx.TensorProto.UINT32):
            fixed.append(numpy_helper.from_array(numpy_helper.to_array(i).astype(np.float32), i.name))
        else:
            fixed.append(i)

    sub = helper.make_graph(
        new_nodes, "sim",
        [helper.make_tensor_value_info(i.name, onnx.TensorProto.FLOAT, None) for i in g.input],
        list(g.output), fixed)
    m = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 16)])
    m.ir_version = 9
    return m, [o.name for o in g.output]


for tag, fn in (("fixed4", "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"),
                ("v3", "rfdetr-nano-s13-gt-int8ms-v3.onnx")):
    m, out_names = build_sim(RUNS / fn)
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"input": x0})
    boxes, labels = outs[0], outs[1]
    sig = 1.0 / (1.0 + np.exp(-labels[0]))
    best = sig.max(axis=0)
    n03 = int((sig.max(axis=1) > 0.3).sum())
    n01 = int((sig.max(axis=1) > 0.1).sum())
    print(f"\n=== {tag} (V7 语义整图模拟, 000011) ===")
    print(f"  boxes: min={boxes.min():.3f} max={boxes.max():.3f}")
    print(f"  sigmoid: col0 max={best[0]:.4f}  col1 max={best[1]:.4f}")
    print(f"  检测数(>0.3): {n03}  (>0.1): {n01}")
    if n03:
        idx = np.argsort(-sig.max(axis=1))[:5]
        for i in idx:
            b = boxes[0, i]
            print(f"    score={sig[i].max():.3f}  box=[{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f}]")
