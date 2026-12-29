# -*- coding: utf-8 -*-
"""int8ms ONNX -> opset-11 图手术（ATC 7.0.RC1 AscendQuant 只注册到 <=14）。

手术项：
1. LayerNormalization -> 11 版原语。mean/var 用 ReduceSum+Div(N)（ReduceSum@11 已证有
   parser，规避 ReduceMean@11 未知风险）；N=prod(dims[axis:]) 取自 fp32 源 shape 推断。
   LN(X,scale,B,axis,eps) = ((X-mean)/sqrt(var+eps))*scale + B
2. Unsqueeze/Squeeze/ReduceMax/ReduceSum：axes 从输入(initializer)转属性
3. Split：split 从输入转属性，删 num_outputs
4. Softmax：17 版无属性=末轴语义 -> 11 版 axis=rank-1 属性
5. GridSample 保留（实测 ATC@11 有 parser）；单 opset import 11；ir_version 保留

用法: python tools/int8ms_to11.py
"""
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
# 可选 --src <name> --out <name>（同目录文件名）用于 fp32 源手术验证
_argv = sys.argv


def _opt(flag, default):
    return _argv[_argv.index(flag) + 1] if flag in _argv else default


SRC = RUNS / _opt("--src", "rfdetr-nano-s13-gt-int8ms.onnx")
FP32 = RUNS / _opt("--fp32", "rfdetr-nano-s13-gathertok.onnx")
OUT = RUNS / _opt("--out", "rfdetr-nano-s13-gt-int8ms-ln11.onnx")
KEEP17 = "--keep17" in _argv  # 仅分解 LN、保持 opset 17（fp32 源 ORT 数值验证用）
print(f"[cfg] src={SRC.name} out={OUT.name} keep17={KEEP17}")

# ---------- shape 映射（fp32 源，标准算子，可完整推断）----------
print("[1] shape inference on fp32 source ...")
fp = onnx.load(str(FP32))
try:
    from onnxruntime.tools.symbolic_shape_inference import SymbolicShapeInference
    inf = SymbolicShapeInference.infer_shapes(fp, auto_merge=True, guess_output_rank=True)
    print("    engine: ORT symbolic (auto_merge)")
except Exception as e:
    inf = onnx.shape_inference.infer_shapes(fp)
    print(f"    engine: onnx official (symbolic failed: {e})")
shape_of = {}
for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output):
    shape_of[vi.name] = [
        d.dim_value if d.HasField("dim_value") else -1
        for d in vi.type.tensor_type.shape.dim]
print(f"    tensors with shape: {len(shape_of)}")

# ---------- 载入量化模型 ----------
print("[2] load int8ms ...")
m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: i for i in g.initializer}


def init_ints(name):
    if name in inits:
        return [int(v) for v in numpy_helper.to_array(inits[name]).ravel()]
    if name in const_vals:  # fp32 源的 axes/split 常以 Constant 节点提供
        return [int(v) for v in const_vals[name].ravel()]
    return None


# Constant 节点值映射（modelslim 产物已折叠为 initializer，fp32 源则保留 Constant 节点）
const_vals = {}
for _n in g.node:
    if _n.op_type == "Constant":
        for _a in _n.attribute:
            if _a.name == "value":
                const_vals[_n.output[0]] = numpy_helper.to_array(_a.t)


# ---------- 1.5) 补缺失 shape ----------
# 官方推断对 GatherElements 等推不全；且 modelslim 导出时部分张量丢了
# "_output_0" 后缀（如 .../act/Mul 实为 fp32 的 .../act/Mul_output_0）。
print("[2.5] fill missing LN-input shapes ...")
fp_outputs = {o for n in fp.graph.node for o in n.output if o}
need = []  # (int8ms 张量名, fp32 查询名)
for node in g.node:
    if node.op_type == "LayerNormalization":
        X = node.input[0]
        shp = shape_of.get(X)
        if (not shp or any(d <= 0 for d in shp)) and X not in [t[0] for t in need]:
            fpn = X if X in fp_outputs else (X + "_output_0" if X + "_output_0" in fp_outputs else X)
            need.append((X, fpn))
still = []
for X, fpn in need:
    known = shape_of.get(fpn)
    if known and all(d > 0 for d in known):
        shape_of[X] = known
        print(f"    alias  {X.split('/')[-1]} <- {fpn.split('/')[-1]} {known}")
    else:
        still.append((X, fpn))
if still:
    from onnx import TensorProto
    import onnxruntime as ort
    for _, fpn in still:
        # graph.output 与 value_info 同名条目会重复，先移除 value_info 里的
        for i in range(len(fp.graph.value_info) - 1, -1, -1):
            if fp.graph.value_info[i].name == fpn:
                del fp.graph.value_info[i]
        fp.graph.output.append(
            helper.make_tensor_value_info(fpn, TensorProto.FLOAT, None))
    sess = ort.InferenceSession(fp.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    x = np.random.rand(*sess.get_inputs()[0].shape).astype(np.float32)
    outs = sess.run(None, {sess.get_inputs()[0].name: x})
    out_map = {o.name: arr for o, arr in zip(sess.get_outputs(), outs)}
    for X, fpn in still:
        shape_of[X] = [int(s) for s in out_map[fpn].shape]
        print(f"    fwd    {X.split('/')[-1]} <- {fpn.split('/')[-1]} {shape_of[X]}")
if not need:
    print("    none missing")


# ---------- 1) LN 分解 ----------
print("[3] decompose LayerNormalization ...")
new_nodes, new_inits = [], []
ln_ok = ln_fb = 0
for node in g.node:
    if node.op_type != "LayerNormalization":
        new_nodes.append(node)
        continue
    axis, eps = -1, 1e-5
    for a in node.attribute:
        if a.name == "axis":
            axis = a.i
        elif a.name == "epsilon":
            eps = a.f
    X, scale = node.input[0], node.input[1]
    B = node.input[2] if len(node.input) >= 3 else ""
    Y = node.output[0]
    b = node.name
    shp = shape_of.get(X)
    r = len(shp) if shp else 0
    ax = (axis + r) if (axis < 0 and r) else axis
    if shp and all(d > 0 for d in shp[ax:]):
        n = int(np.prod(shp[ax:]))
        nc, ec = f"{b}_N", f"{b}_eps"
        new_inits += [
            numpy_helper.from_array(np.array(n, np.float32), nc),
            numpy_helper.from_array(np.array(eps, np.float32), ec)]
        s, mn, d, d2 = f"{b}_sum", f"{b}_mean", f"{b}_d", f"{b}_d2"
        s2, vr, ve, sd = f"{b}_sum2", f"{b}_var", f"{b}_ve", f"{b}_std"

        def _rs(name, inp, out, ax):
            """ReduceSum：11 用 axes 属性，17 用 initializer 输入。"""
            if KEEP17:
                an = f"{name}_ax"
                new_inits.append(numpy_helper.from_array(
                    np.array([ax], np.int64), an))
                return helper.make_node("ReduceSum", [inp, an], [out],
                                        keepdims=1, name=name)
            return helper.make_node("ReduceSum", [inp], [out], axes=[ax],
                                    keepdims=1, name=name)

        new_nodes += [
            _rs(s, X, s, ax),
            helper.make_node("Div", [s, nc], [mn], name=mn),
            helper.make_node("Sub", [X, mn], [d], name=d),
            helper.make_node("Mul", [d, d], [d2], name=d2),
            _rs(s2, d2, s2, ax),
            helper.make_node("Div", [s2, nc], [vr], name=vr),
            helper.make_node("Add", [vr, ec], [ve], name=ve),
            helper.make_node("Sqrt", [ve], [sd], name=sd),
            helper.make_node("Div", [d, sd], [f"{b}_dn"], name=f"{b}_dn"),
            helper.make_node("Mul", [f"{b}_dn", scale], [f"{b}_gs"], name=f"{b}_gs"),
        ]
        last = [f"{b}_gs"] + ([B] if B else [])
        new_nodes.append(helper.make_node("Add", last, [Y], name=f"{b}_y"))
        ln_ok += 1
    else:
        print(f"    [fb] {node.name}: X={X} shp={shp} axis={axis}")
        # 无 shape 回退：ReduceMean（parser 风险自担，理论上不应走到）
        mn, d, d2, ec = f"{b}_mean", f"{b}_d", f"{b}_d2", f"{b}_eps"
        new_inits.append(numpy_helper.from_array(np.array(eps, np.float32), ec))
        new_nodes += [
            helper.make_node("ReduceMean", [X], [mn], axes=[ax], keepdims=1, name=mn),
            helper.make_node("Sub", [X, mn], [d], name=d),
            helper.make_node("Mul", [d, d], [d2], name=d2),
            helper.make_node("ReduceMean", [d2], [f"{b}_var"], axes=[ax], keepdims=1, name=f"{b}_var"),
            helper.make_node("Add", [f"{b}_var", ec], [f"{b}_ve"], name=f"{b}_ve"),
            helper.make_node("Sqrt", [f"{b}_ve"], [f"{b}_std"], name=f"{b}_std"),
            helper.make_node("Div", [d, f"{b}_std"], [f"{b}_dn"], name=f"{b}_dn"),
            helper.make_node("Mul", [f"{b}_dn", scale], [f"{b}_gs"], name=f"{b}_gs"),
        ]
        last = [f"{b}_gs"] + ([B] if B else [])
        new_nodes.append(helper.make_node("Add", last, [Y], name=f"{b}_y"))
        ln_fb += 1
print(f"    LN decomposed: ReduceSum路线 {ln_ok}, ReduceMean回退 {ln_fb}")

# ---------- 2/3/4) 形态转换 ----------
print("[4] form conversion (axes/split input->attr, softmax axis) ...")
final_nodes = list(new_nodes) if KEEP17 else []
if KEEP17:
    print("    [skip] keep17 mode: no form conversion / no audit")
else:
    cvt = {"Unsqueeze": 0, "Squeeze": 0, "ReduceMax": 0, "ReduceSum": 0,
           "ReduceMean": 0, "Split": 0, "Softmax": 0}
    for node in new_nodes:
        t = node.op_type
        if t in ("Unsqueeze", "Squeeze", "ReduceMax", "ReduceSum", "ReduceMean"):
            if len(node.input) >= 2 and init_ints(node.input[1]) is not None:
                axes = init_ints(node.input[1])
                del node.input[1]
                node.attribute.append(helper.make_attribute("axes", axes))
                cvt[t] += 1
        elif t == "Split":
            if len(node.input) >= 2 and init_ints(node.input[1]) is not None:
                sp = init_ints(node.input[1])
                del node.input[1]
                node.attribute.append(helper.make_attribute("split", sp))
            for i in range(len(node.attribute) - 1, -1, -1):
                if node.attribute[i].name == "num_outputs":
                    del node.attribute[i]
            cvt["Split"] += 1
        elif t == "Softmax":
            has_axis = any(a.name == "axis" for a in node.attribute)
            if not has_axis:
                r = len(shape_of.get(node.input[0], []))
                node.attribute.append(helper.make_attribute("axis", r - 1 if r else -1))
                cvt["Softmax"] += 1
        final_nodes.append(node)
    print("   ", cvt)

# 审计：转换后这些 op 应只剩 1 个输入（axes 已成属性），残留多输入 = 17 形态漏网
if not KEEP17:
    from collections import Counter
    cnt = Counter(n.op_type for n in final_nodes)
    print("    op counts:", dict(sorted(cnt.items(), key=lambda kv: -kv[1])))
    sus = [(n.op_type, n.name, list(n.input)) for n in final_nodes
           if n.op_type in ("Unsqueeze", "Squeeze", "ReduceMax", "ReduceSum",
                            "ReduceMean", "Split")
           and len(n.input) >= 2]
    print(f"    leftover 17-form ops (multi-input): {len(sus)}")
    for s in sus[:8]:
        print("     ", s)

# ---------- 重建图 ----------
op_ver = 17 if KEEP17 else 11
print(f"[5] rebuild graph (single opset {op_ver}) ...")
del g.node[:]
g.node.extend(final_nodes)
g.initializer.extend(new_inits)
m2 = helper.make_model(g, opset_imports=[helper.make_opsetid("", op_ver)])
m2.ir_version = m.ir_version
onnx.save(m2, str(OUT))
print(f"    saved {OUT}")

# ---------- 结构自检 ----------
print("[6] structural check ...")
avail = {i.name for i in g.initializer} | {i.name for i in g.input}
for n in g.node:
    avail.update(o for o in n.output if o)
missing = []
for n in g.node:
    for i in n.input:
        if i and i not in avail:
            missing.append((n.name, i))
outs_ok = all(o in avail for o in (x.name for x in g.output))
print(f"    nodes={len(g.node)}")
print(f"    unresolved inputs: {len(missing)} {missing[:5]}")
print(f"    graph outputs reachable: {outs_ok}")
