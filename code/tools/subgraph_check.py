# -*- coding: utf-8 -*-
"""本地子图验证 memory 污染根源。

图结构 (inspect_memory_path.py 结论):
  cv2 量化Conv -> AscendDequant(tap79) -> Transpose -> LN(cv2/bn) -> SiLU
  -> LN(stages.0.1) -> Transpose -> Reshape -> Transpose -> Where_1 -> memory

两个假设:
  H_P: 板上 b_79 (cv2 Dequant 输出) per-channel 失真, 经 LN 传播成污染 memory
  H_F: b_79 正常, 错在 LN/SiLU/Where 段的板上执行 (ATC 融合 bug)

区分: 用板上 b_79 喂本地 ORT 跑这段纯 fp32 子图 (标准算子):
  - 若子图输出复现 0.105x-0.268 污染 -> H_P (根源在 cv2 量化链)
  - 若子图输出干净 (corr 高, 缩放=1) -> H_F (板上 fp32 段执行 bug)
自检: 用 fp32 真值 Y_79 过子图应得 X_true (corr~=1)。
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"
START = "/backbone/backbone.0/projector/stages.0/stages.0.0/cv2/conv/Conv_output_0"
END = "/transformer/Where_1_output_0"
NOT2 = "/transformer/Not_2_output_0"

# ---------- 1. 提取子图 (int8 图中 START 之后到 END 的 fp32 算子段) ----------
mq = onnx.load(str(SRC))
g = mq.graph
prod, cons = {}, {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n
    for i in n.input:
        cons.setdefault(i, []).append(n)

# 中游 = START 可达 ∩ END 祖先 (排除 AscendDequant 起点节点本身)
down = {START}
queue = [START]
while queue:
    t = queue.pop()
    for n in cons.get(t, []):
        for o in n.output:
            if o and o not in down:
                down.add(o)
                queue.append(o)
up = {END}
queue = [END]
while queue:
    t = queue.pop()
    n = prod.get(t)
    if n is None:
        continue
    for i in n.input:
        if i not in up:
            up.add(i)
            queue.append(i)
mid = down & up
import copy
sub_nodes = []
for n in g.node:
    if n.op_type == "AscendDequant":
        continue
    if not any(o in mid for o in n.output):
        continue
    nn = copy.deepcopy(n)
    if nn.op_type == "Reshape":  # opset11 无 allowzero, ATC 宽松 ORT 拒绝, 删掉(=0 等价)
        for a in list(nn.attribute):
            if a.name == "allowzero":
                nn.attribute.remove(a)
    sub_nodes.append(nn)
print(f"子图节点数: {len(sub_nodes)}")
for n in sub_nodes:
    print(f"  {n.op_type:<12} {n.name}")

# 需要的 initializer
need_init = set()
for n in sub_nodes:
    for i in n.input:
        if any(i == t.name for t in g.initializer):
            need_init.add(i)
# 子图外部动态输入
ext_dyn = []
sub_outs = {o for m in sub_nodes for o in m.output}
for n in sub_nodes:
    for i in n.input:
        if i != START and i not in need_init and i not in sub_outs:
            print(f"   [外部输入] {i}")
            ext_dyn.append(i)
ext_dyn = sorted(set(ext_dyn))
print(f"外部动态输入: {ext_dyn}")

sg = onnx.GraphProto()
sg.name = "memory_path_sub"
for i in g.initializer:
    if i.name in need_init:
        sg.initializer.append(i)
for n in sub_nodes:
    sg.node.append(n)
sg.input.append(helper.make_tensor_value_info(START, onnx.TensorProto.FLOAT, None))
for e in ext_dyn:
    sg.input.append(helper.make_tensor_value_info(e, onnx.TensorProto.FLOAT, None))
sg.output.append(helper.make_tensor_value_info(END, onnx.TensorProto.FLOAT, None))
ms = onnx.ModelProto()
ms.ir_version = mq.ir_version
ms.opset_import.extend(mq.opset_import)
ms.graph.CopyFrom(sg)
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(ms.SerializeToString(), so, providers=["CPUExecutionProvider"])
print("子图 ORT 会话 OK, inputs:", [i.name for i in sess.get_inputs()])

# ---------- 2. fp32 图前向: Not_2, X_true, Y_79 ----------
mfp = onnx.load(str(FP32))
gfp = mfp.graph
fp_outs = {o for n in gfp.node for o in n.output if o}
want = [w for w in (END,) if w in fp_outs]
print(f"fp32 图有目标张量: {want}")
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in want:
        del gfp.value_info[i]
for w in want:
    gfp.output.append(helper.make_tensor_value_info(w, onnx.TensorProto.FLOAT, None))
so2 = ort.SessionOptions()
so2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sfp = ort.InferenceSession(mfp.SerializeToString(), so2, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = sfp.run(None, {sfp.get_inputs()[0].name: x0})
val = {o.name: np.asarray(a, dtype=np.float64) for o, a in zip(sfp.get_outputs(), outs)}
not2 = val.get(NOT2)  # int8 图里是 initializer, fp32 图里可能无此节点输出
X_true = val[END]
print(f"X_true {X_true.shape} mean={X_true.mean():.4f} std={X_true.std():.4f}")

sub_in = [i.name for i in sess.get_inputs()]
print(f"子图输入: {sub_in}")


def run_sub(start_arr):
    feed = {n: start_arr.astype(np.float32) for n in sub_in}
    return np.asarray(sess.run(None, feed)[0], dtype=np.float64)

# ---------- 3. 板上 b_79 与 fp32 真值 Y_79 ----------
board = np.load(RUNS / "tap_board_all_000011.npz")
fpv = np.load(RUNS / "tap_fp32_000011_all.npz")
assert len(board.files) == 107, len(board.files)
b79 = np.asarray(board["out_81"], dtype=np.float64)
Y79 = np.asarray(fpv[START], dtype=np.float64)
print(f"b79(board) {b79.shape} mean={b79.mean():.4f} std={b79.std():.4f}")
print(f"Y79(fp32)  {Y79.shape} mean={Y79.mean():.4f} std={Y79.std():.4f}")

def stat(tag, pred):
    p = pred.ravel()
    t = X_true.ravel()
    c = float(np.corrcoef(p, t)[0, 1])
    A = np.stack([t, np.ones_like(t)], 1)
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    a, b0 = float(coef[0]), float(coef[1])
    rel = float(np.abs(p - t).mean() / (np.abs(t).mean() + 1e-9))
    print(f"{tag:<28} corr={c:+.4f}  fit=pred~{a:+.4f}*X{b0:+.4f}  relerr={rel:.3f}")
    return c, a, b0

# ---------- 4. 三次子图前向 ----------
print("\n=== 子图传播对比 (pred vs X_true=Where_1_output_0) ===")
# a. 自检: fp32 真值 Y79 -> 应= X_true
Xa = run_sub(Y79)
stat("自检 Y79(fp32)->pred", Xa)
# b. 板上 b79 -> 看是否复现污染
Xb = run_sub(b79)
stat("板上 b79 -> pred", Xb)
# c. 板上 b79 全局缩放到 fp32 尺度 (排除"纯全局缩放被 LN 洗掉"的干扰, 数值上应同 b)
s_fit = float((Y79.ravel() * b79.ravel()).sum() / (b79.ravel() ** 2).sum())
Xc = run_sub(b79 * s_fit)
stat(f"板上 b79*{s_fit:.3f} -> pred", Xc)

print("\n=== b79 vs Y79 逐通道失真检查 (H_P 证据) ===")
# NCHW (1,O,H,W): 逐通道相关
b_c = b79[0] if b79.ndim == 4 else b79.reshape(1, -1)
Y_c = Y79[0] if Y79.ndim == 4 else Y79.reshape(1, -1)
if b79.ndim == 4:
    per_c = [float(np.corrcoef(b79[0, c].ravel(), Y79[0, c].ravel())[0, 1]) for c in range(b79.shape[1])]
    per_c = np.array(per_c)
    print(f"逐通道 corr: min={per_c.min():.3f} p25={np.percentile(per_c,25):.3f} "
          f"med={np.median(per_c):.3f} p75={np.percentile(per_c,75):.3f} max={per_c.max():.3f}")
    ratio_c = np.median(b79[0] / (Y79[0] + 1e-12), axis=(1, 2))
    print(f"逐通道幅度比 med: min={ratio_c.min():.3f} max={ratio_c.max():.3f} "
          f"mean={ratio_c.mean():.3f} (纯全局缩放应各通道一致)")
else:
    print(f"(非 4 维, 跳过逐通道: shape={b79.shape})")
