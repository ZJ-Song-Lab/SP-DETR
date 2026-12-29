# -*- coding: utf-8 -*-
"""整图替换法: AscendQuant/AscendDequant -> 标准算子, ORT fp32 全图模拟.

消除子图回溯的一切重建争议: 从图输入一路推理, dump 全部 104 tap,
与 board dump 逐 tap 对照 -> 全图最终损坏地图.

替换:
  AscendQuant(X, scale=sa, offset=offa):
    V1: q = clip(round(X*sa) + offa, -128, 127)
    V7: q = clip(round(X*sa),        -128, 127)   (板上实测语义)
  AscendDequant(acc, S_u64bits): out = acc * S_f32

其它修正 (modelslim 导出 quirk):
  - GridSample mode/padding_mode 空串 -> "bilinear"/"zeros"
  - Unsqueeze/ReduceSum axes attr -> 输入 (opset16)
  - int8 W / int32 Gemm bias -> fp32 initializer (值不变)
"""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
tmeta = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

mq = onnx.load(str(RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"))
gq = mq.graph
qinit = {i.name: numpy_helper.to_array(i) for i in gq.initializer}
qprod = {}
for n in gq.node:
    for o in n.output:
        if o:
            qprod[o] = n

tap_names = [t["tap"] for t in tmeta]          # = Dequant 输出名
tap_set = set(tap_names)


def decode_S(v):
    v = np.asarray(v)
    if v.dtype in (np.int64, np.uint64):
        return (v.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32) \
            .view(np.float32).reshape(-1)[0].astype(np.float32)
    return np.float32(np.ravel(v)[0])


def build_variant(V7=True):
    """返回替换后 (可 ORT 推理的) 模型."""
    new_nodes = []
    new_inits = list(gq.initializer)
    init_names = {i.name for i in gq.initializer}

    def add_init(arr, base):
        nm = base
        k = 0
        while nm in init_names:
            nm = f"{base}_{k}"
            k += 1
        init_names.add(nm)
        new_inits.append(numpy_helper.from_array(arr, nm))
        return nm

    # clip 常量
    cmin = add_init(np.float32(-128.0), "clip_min")
    cmax = add_init(np.float32(127.0), "clip_max")

    for n in gq.node:
        t = n.op_type
        if t == "AscendQuant":
            sa = next(a.f for a in n.attribute if a.name == "scale")
            offa = next((a.f for a in n.attribute if a.name == "offset"), 0.0)
            X = n.input[0]
            out = n.output[0]
            base = (n.name or "q")
            sa_n = add_init(np.float32(sa), base + "_sa")
            m1 = helper.make_node("Mul", [X, sa_n], [out + "_m"])
            r1 = helper.make_node("Round", [out + "_m"], [out + "_r"])
            cur = out + "_r"
            if not V7 and offa != 0.0:
                of_n = add_init(np.float32(offa), base + "_of")
                a1 = helper.make_node("Add", [cur, of_n], [out + "_a"])
                cur = out + "_a"
            cl = helper.make_node("Clip", [cur, cmin, cmax], [out])
            new_nodes.extend([m1, r1, cl])
        elif t == "AscendDequant":
            acc = n.input[0]
            Sname = n.input[1]
            out = n.output[0]
            base = (n.name or "dq")
            Sf = decode_S(qinit[Sname])
            S_n = add_init(np.float32(Sf), base + "_S")
            mul = helper.make_node("Mul", [acc, S_n], [out])
            new_nodes.append(mul)
        elif t == "Unsqueeze" and len(n.input) == 1:
            axes = list(next(a.ints for a in n.attribute if a.name == "axes"))
            ax_n = add_init(np.array(axes, dtype=np.int64), (n.name or "u") + "_ax")
            nc = helper.make_node("Unsqueeze", [n.input[0], ax_n], list(n.output), n.name)
            new_nodes.append(nc)
        elif t == "ReduceSum" and len(n.input) == 1:
            axes = None
            keepdims = 1
            for a in n.attribute:
                if a.name == "axes":
                    axes = list(a.ints)
                elif a.name == "keepdims":
                    keepdims = a.i
            ax_n = add_init(np.array(axes, dtype=np.int64),
                           (n.name or "rs") + "_ax")
            nc = helper.make_node("ReduceSum", [n.input[0], ax_n], list(n.output), n.name,
                                  keepdims=keepdims,
                                  noop_with_empty_axes=0)
            new_nodes.append(nc)
        elif t == "Split" and len(n.input) == 1 and any(a.name == "split" for a in n.attribute):
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            splits = list(next(a.ints for a in n.attribute if a.name == "split"))
            sp_n = add_init(np.array(splits, dtype=np.int64), (n.name or "sp") + "_v")
            nc = helper.make_node("Split", [n.input[0], sp_n], list(n.output), n.name,
                                  axis=axis)
            new_nodes.append(nc)
        elif t == "GridSample":
            nc = helper.make_node("GridSample", list(n.input), list(n.output), n.name,
                                  mode="bilinear", padding_mode="zeros",
                                  align_corners=0)
            new_nodes.append(nc)
        else:
            new_nodes.append(n)

    # initializer 类型修正: 算术算子输入的 int8/int32 -> fp32 (值不变)
    fixed_inits = []
    arith = {"Add", "Mul", "Sub", "Div", "MatMul", "Gemm", "Conv"}
    conv_names = set()
    for n in new_nodes:
        if n.op_type in arith:
            for ip in n.input:
                if ip:
                    conv_names.add(ip)
    for i in new_inits:
        if i.name in conv_names and i.data_type in (
                onnx.TensorProto.INT8, onnx.TensorProto.INT32, onnx.TensorProto.UINT8,
                onnx.TensorProto.INT64, onnx.TensorProto.UINT32):
            a = numpy_helper.to_array(i).astype(np.float32)
            fixed_inits.append(numpy_helper.from_array(a, i.name))
        else:
            fixed_inits.append(i)

    sub = helper.make_graph(
        new_nodes, "full",
        [helper.make_tensor_value_info(i.name, onnx.TensorProto.FLOAT, None) for i in gq.input],
        [helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None)
         for o in list(dict.fromkeys(list(tap_names)))],
        fixed_inits)
    m = helper.make_model(sub, opset_imports=[onnx.helper.make_opsetid("", 16)])
    m.ir_version = 9
    return m


so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
x0 = np.load(RUNS / "dump_input_000011.npy")
brd = np.load(RUNS / "tap_board_fixed4_000011.npz")

for tag, V7 in (("V7", True), ("V1", False)):
    print(f"\n=== {tag} (q={'round(X·sa)' if V7 else 'round(X·sa)+offa'}) 整图推理 ===")
    m = build_variant(V7)
    (RUNS / f"fullsim_{tag}_fixed4.onnx").write_bytes(m.SerializeToString())
    sess = ort.InferenceSession((RUNS / f"fullsim_{tag}_fixed4.onnx").read_bytes(),
                                so, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {gq.input[0].name: x0})
    ideal = {nm: o for nm, o in zip(tap_names, outs)}
    np.savez(RUNS / f"fullsim_{tag}_000011.npz",
             **{f"out_{i+2}": v for i, (nm, v) in enumerate(ideal.items())},
             allow_pickle=False)
    print(f"  已保存 fullsim_{tag}_000011.npz ({len(tap_names)} taps)")

print("\n逐 tap 对照 (ideal 整图 vs board):")
print(f"{'row':>4s} {'corr':>8s} {'slope':>7s} {'maxdiff':>10s}  链名")
for V7tag in ("V7", "V1"):
    ideal_npz = np.load(RUNS / f"fullsim_{V7tag}_000011.npz")
    print(f"\n--- {V7tag} ---")
    bad = []
    for r, t in enumerate(tmeta):
        a = np.asarray(ideal_npz[f"out_{r+2}"], dtype=np.float64).ravel()
        b = np.asarray(brd[f"out_{r+2}"], dtype=np.float64).ravel()
        if a.shape != b.shape:
            print(f"{r:4d} shape mismatch {a.shape} vs {b.shape}")
            continue
        cc = np.corrcoef(a, b)[0, 1]
        m = np.abs(a) > 1e-9
        slope = float(np.median(b[m] / a[m])) if m.any() else float("nan")
        if cc < 0.99 or not (0.9 < slope < 1.1):
            bad.append(r)
            name = "/".join(t["tap"].split("/")[-3:])
            print(f"{r:4d} {cc:8.4f} {slope:7.3f} {np.abs(a-b).max():10.3f}  {name}  <<<")
    print(f"{V7tag} 异常链: {bad}")
