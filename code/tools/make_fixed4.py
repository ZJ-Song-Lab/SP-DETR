# -*- coding: utf-8 -*-
"""fixed4 = fixed3 (LN N 修复) + MatMul_4 fp32 手术 (从 fixed2 拷贝模式)。

手术内容 (decoder layers.0/self_attn 的 attention@V, V 是 object-query 常数):
  删 3 节点: AscendQuant MatMul_4_quant88 / MatMul MatMul_4 / AscendDequant MatMul_4_dequant89
  加 1 节点: MatMul MatMul_4_fp32fix (Softmax_output_0 @ v_const) -> MatMul_4_output_0
  拷贝 initializer: v_const_layers0_selfattn (1,8,300,32) fp32
  删孤儿 initializer: MatMul_4 的 B 输入 + dequant 的 scale

验证: fp32 图前向, softmax_out @ v_const vs fp32 MatMul_4 输出, corr 应=1。
"""
import copy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed3.onnx"
FIXED2 = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed2.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
OUT = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"

m = onnx.load(str(SRC))
g = m.graph
g2 = onnx.load(str(FIXED2)).graph

# ---- 从 fixed2 取模板节点与 v_const ----
tpls = [n for n in g2.node if n.name and n.name.endswith("MatMul_4_fp32fix")]
assert len(tpls) == 1, f"fixed2 模板节点数 {len(tpls)}"
tpl = copy.deepcopy(tpls[0])
vcs = [i for i in g2.initializer if i.name == "v_const_layers0_selfattn"]
assert len(vcs) == 1, f"fixed2 v_const 数 {len(vcs)}"
vc_init = copy.deepcopy(vcs[0])
vc = numpy_helper.to_array(vc_init)
print(f"模板: {tpl.name} op={tpl.op_type} in={list(tpl.input)} out={list(tpl.output)}")
print(f"v_const: shape={vc.shape} dtype={vc.dtype} min={vc.min():.3f} max={vc.max():.3f}")

# ---- 在 fixed3 中定位 3 个节点 ----
q88 = [n for n in g.node if n.op_type == "AscendQuant" and n.name and n.name.endswith("MatMul_4_quant88")]
mm4 = [n for n in g.node if n.op_type == "MatMul" and n.name and n.name.endswith("/layers.0/self_attn/MatMul_4")]
d89 = [n for n in g.node if n.op_type == "AscendDequant" and n.name and n.name.endswith("MatMul_4_dequant89")]
assert len(q88) == len(mm4) == len(d89) == 1, (len(q88), len(mm4), len(d89))
q88, mm4, d89 = q88[0], mm4[0], d89[0]
print(f"\n删除: {q88.name} ({q88.op_type})")
print(f"删除: {mm4.name} ({mm4.op_type}) in={list(mm4.input)} -> {list(mm4.output)}")
print(f"删除: {d89.name} ({d89.op_type})")

# 链条确认
assert mm4.input[0] == q88.output[0], "quant -> matmul 链断裂"
assert d89.input[0] == mm4.output[0], "matmul -> dequant 链断裂"
out_name = d89.output[0]
softmax_in = q88.input[0]
print(f"链条 OK: {softmax_in} -> quant -> matmul -> dequant -> {out_name}")
assert tpl.output[0] == out_name, f"模板输出 {tpl.output[0]} != {out_name}"
assert tpl.input[0] == softmax_in, f"模板输入 {tpl.input[0]} != {softmax_in}"

# 下游消费者
cons = [n.name for n in g.node if out_name in n.input]
print(f"下游消费者: {cons}")

# ---- 手术 ----
orphans = [mm4.input[1], d89.input[1]]
idx = list(g.node).index(mm4)
for n in (q88, mm4, d89):
    g.node.remove(n)
g.node.insert(min(idx, len(g.node)), tpl)
g.initializer.append(vc_init)

# 孤儿确认与删除
used = set()
for n in g.node:
    used.update(i for i in n.input if i)
for o in orphans:
    assert o not in used, f"{o} 仍被引用!"
    names = [i.name for i in g.initializer]
    if o in names:
        del g.initializer[names.index(o)]
        print(f"删孤儿 initializer: {o}")
    else:
        print(f"孤儿 {o} 不在 initializer (忽略)")

onnx.save(m, str(OUT))
print(f"\nsaved {OUT.name}: nodes={len(g.node)} inits={len(g.initializer)}")

# ---- 验证: fp32 前向 softmax @ v_const vs MatMul_4 真值 ----
mfp = onnx.load(str(FP32))
gfp = mfp.graph
fp_names = {o for n in gfp.node for o in n.output if o}


def fp_name(nm):
    for cand in (nm, nm + "_output_0", nm.replace("_output_0", "")):
        if cand in fp_names:
            return cand
    return None


sm = fp_name(softmax_in)
mm_out = fp_name(out_name)
assert sm and mm_out, (sm, mm_out)
for coll in (gfp.value_info,):
    for i in range(len(coll) - 1, -1, -1):
        if coll[i].name in (sm, mm_out):
            del coll[i]
gfp.output.append(helper.make_tensor_value_info(sm, onnx.TensorProto.FLOAT, None))
gfp.output.append(helper.make_tensor_value_info(mm_out, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x = np.load(RUNS / "dump_input_000011.npy")
outs = sess.run(None, {sess.get_inputs()[0].name: x})
val = {o.name: arr for o, arr in zip(sess.get_outputs(), outs)}
S = val[sm].astype(np.float64)
Y = val[mm_out].astype(np.float64)
pred = S @ vc.astype(np.float64)
c = float(np.corrcoef(pred.ravel(), Y.ravel())[0, 1])
rel = float(np.abs(pred - Y).mean() / (np.abs(Y).mean() + 1e-9))
print(f"\nv_const 验证: softmax@v_const vs fp32 MatMul_4  corr={c:+.6f} relerr={rel:.2e}")
print(f"shapes: softmax={S.shape} v_const={vc.shape} out={Y.shape}")
