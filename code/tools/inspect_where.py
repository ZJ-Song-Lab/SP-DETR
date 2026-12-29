# -*- coding: utf-8 -*-
"""定位 int8 图 memory 段的语义错误: Where_1 cond / LN 参数 / Reshape 常数, int8 vs fp32 对比。

subgraph_check.py 证明: fp32 真值 Y79 过 int8 图的 LN/SiLU/LN/Reshape/Where 段
得到 0.116*X-0.265 而非 X_true -> int8 图该段语义错误 (图级 bug, 板上执行无辜)。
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

mq = onnx.load(str(SRC))
g = mq.graph
iq = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {o: n for n in g.node for o in n.output if o}
node_by_name = {n.name: n for n in g.node}

mfp = onnx.load(str(FP32))
gfp = mfp.graph
ifp = {i.name: numpy_helper.to_array(i) for i in gfp.initializer}
prodfp = {o: n for n in gfp.node for o in n.output if o}
nodefp = {n.name: n for n in gfp.node}

print("=" * 90)
print("[1] Where_1 对比")
wq = node_by_name.get("/transformer/Where_1")
wf = nodefp.get("/transformer/Where_1")
print(f"int8 Where_1 inputs: {list(wq.input)}")
print(f"fp32 Where_1 inputs: {list(wf.input) if wf else '!! 无同名节点'}")
not2_q = iq.get(NOT2)
print(f"int8 Not_2 initializer: dtype={not2_q.dtype} shape={not2_q.shape} "
      f"True数={int(np.sum(not2_q))}/{not2_q.size}")
if wf is not None:
    not2_f_src = wf.input[0]
    if not2_f_src in ifp:
        not2_f = ifp[not2_f_src]
        print(f"fp32  cond 也是 initializer {not2_f_src}: True数={int(np.sum(not2_f))}/{not2_f.size}")
        if not2_q.shape == not2_f.shape:
            same = np.array_equal(not2_q, not2_f)
            print(f"int8 vs fp32 cond 相同: {same}")
    else:
        print(f"fp32  cond 来自节点输出: {not2_f_src}")
x_branch_q = wq.input[1]
x_branch_f = wf.input[1] if wf else None
for tag, d, nm in (("int8", iq, x_branch_q), ("fp32", ifp, x_branch_f)):
    if nm in d:
        a = d[nm]
        print(f"{tag} X分支 initializer {nm}: shape={a.shape} mean={a.mean():.4f} std={a.std():.4f}")
    else:
        print(f"{tag} X分支 {nm} 不是 initializer")

print()
print("=" * 90)
print("[2] Reshape shape 常数对比")
rq = node_by_name.get("/transformer/Reshape")
rf = nodefp.get("/transformer/Reshape")
print(f"int8 Reshape in: {list(rq.input)}  shape值={np.ravel(iq[rq.input[1]]).tolist()}")
if rf is not None:
    if rf.input[1] in ifp:
        print(f"fp32 Reshape in: {list(rf.input)}  shape值={np.ravel(ifp[rf.input[1]]).tolist()}")
    else:
        print(f"fp32 Reshape shape 来自节点: {prodfp.get(rf.input[1]).name if prodfp.get(rf.input[1]) else '?'}")

print()
print("=" * 90)
print("[3] LN 参数对比 (cv2/bn 与 stages.0.1)")
LN_PARAMS = [
    "backbone.0.projector.stages.0.0.cv2.bn.weight",
    "backbone.0.projector.stages.0.0.cv2.bn.bias",
    "backbone.0.projector.stages.0.1.weight",
    "backbone.0.projector.stages.0.1.bias",
]
for p in LN_PARAMS:
    a, b = iq.get(p), ifp.get(p)
    if a is None or b is None:
        print(f"{p}: int8={'有' if a is not None else '无'} fp32={'有' if b is not None else '无'}")
        continue
    same = a.shape == b.shape and np.allclose(a, b)
    print(f"{p}: 相同={same}  int8[{a.min():.4f},{a.max():.4f}] fp32[{b.min():.4f},{b.max():.4f}]"
          f"{'' if same else f'  maxdiff={np.abs(a-b).max() if a.shape==b.shape else 'shape差'}'}")
for tag, gr, d in (("int8", g, iq), ("fp32", gfp, ifp)):
    for ln in ("cv2/bn", "stages.0/stages.0.1"):
        for kind in ("eps", "N"):
            nm = None
            for i in gr.initializer:
                if kind in i.name and ln.split("/")[0] in i.name:
                    nm = i.name
                    break
    # 直接找名字带 LayerNormalization_eps / _N 的
eps_q = sorted(n for n in iq if "LayerNormalization_eps" in n and "stages.0" in n)
n_q = sorted(n for n in iq if n.endswith("LayerNormalization_N") and "stages.0" in n)
print(f"int8 eps/N 名单: {eps_q} / {n_q}")
for nm in eps_q:
    print(f"  int8 {nm} = {np.ravel(iq[nm]).tolist()}  fp32同值: "
          f"{np.ravel(ifp[nm]).tolist() if nm in ifp else '!! fp32 无'}")
for nm in n_q:
    print(f"  int8 {nm} = {np.ravel(iq[nm]).tolist()}  fp32同值: "
          f"{np.ravel(ifp[nm]).tolist() if nm in ifp else '!! fp32 无'}")

print()
print("=" * 90)
print("[4] fp32 图这段的结构 (START 消费链, 同名节点存在性)")
cur = START
path = []
while True:
    n = prodfp.get(cur)
    if n is None:
        break
    path.append((n.op_type, n.name))
    nxt = [o for o in n.output]
    nxt2 = [o for o in nxt if o and any(o in m.input for m in gfp.node)]
    # 沿 memory 主链走: 找到 END 为止 (只走单链)
    if END in nxt:
        path.append((prodfp[END].op_type, prodfp[END].name))
        break
    # 取第一个消费者链上的输出
    nxt = [o for o in nxt if o != cur]
    if not nxt:
        break
    cur = nxt[0]
for t, nm in path:
    print(f"  {t:<16} {nm}")

print()
print("=" * 90)
print("[5] 子图输出常数占比 (Y79 输入)")
# 用 subgraph_check 的子图: Where 常数填充检测
board = np.load(RUNS / "tap_board_all_000011.npz")
fpv = np.load(RUNS / "tap_fp32_000011_all.npz")
Y79 = np.asarray(fpv[START], dtype=np.float64)
xb = wq.input[1]
if xb in iq:
    cst = np.asarray(iq[xb], dtype=np.float64)
    print(f"Where X分支常数 ortshared 值样本: {np.ravel(cst)[:6].tolist()} ...")
# X_true 与子图输出的常数匹配率, 用上一脚本思路快速重算:
# 若 X_true 中部分位置 == ortshared 常数 -> fp32 图也做同样填充, cond 正常
# 看 X_true 行级: 是否大部分行等于同一常数
xt_src = prodfp.get(END)
print(f"fp32 Where_1 -> X_true: 已由 subgraph_check 前向取得 (1,1024,256)")

# X_true 每行 std (准常数行检测) -> 用 fpv npz? X_true 不在 fpv (那是 105 tap). 需要重跑前向.
want = [END]
for i in range(len(gfp.value_info) - 1, -1, -1):
    if gfp.value_info[i].name in want:
        del gfp.value_info[i]
for wnm in want:
    gfp.output.append(helper.make_tensor_value_info(wnm, onnx.TensorProto.FLOAT, None))
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sfp = ort.InferenceSession(mfp.SerializeToString(), so, providers=["CPUExecutionProvider"])
x0 = np.load(RUNS / "dump_input_000011.npy")
outs = sfp.run(None, {sfp.get_inputs()[0].name: x0})
X_true = np.asarray(outs[-1], dtype=np.float64)
row_std = X_true[0].std(axis=1)
print(f"X_true 行std: min={row_std.min():.4f} med={np.median(row_std):.4f} max={row_std.max():.4f}")
n_const_rows = int((row_std < 1e-4).sum())
print(f"准常数行数: {n_const_rows}/1024")
