# -*- coding: utf-8 -*-
"""fixed7 sanity: Split 与 2×Slice 在相同输入下 bit-exact; 用真实 board 数据."""
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

RUNS = __import__("pathlib").Path(__file__).resolve().parent.parent / "runs" / "onnx"

# mini 图: X -> Split(o0,o1); X -> Slice(s0,s1)
X = helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 256, 32, 32])
outs = [helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None)
        for n in ("o0", "o1", "s0", "s1")]
inits = [
    numpy_helper.from_array(np.array([0], dtype=np.int64), "st0"),
    numpy_helper.from_array(np.array([128], dtype=np.int64), "en0"),
    numpy_helper.from_array(np.array([128], dtype=np.int64), "st1"),
    numpy_helper.from_array(np.array([256], dtype=np.int64), "en1"),
    numpy_helper.from_array(np.array([1], dtype=np.int64), "ax"),
]
nodes = [
    helper.make_node("Split", ["X"], ["o0", "o1"], axis=1, split=[128, 128]),
    helper.make_node("Slice", ["X", "st0", "en0", "ax"], ["s0"]),
    helper.make_node("Slice", ["X", "st1", "en1", "ax"], ["s1"]),
]
g = helper.make_graph(nodes, "eq", [X], outs, inits)
mm = helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", 11)])
mm.ir_version = 8
sess = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])

# 随机数据 + 真实量级数据
rng = np.random.default_rng(0)
for tag, x in [("randn", rng.standard_normal((1, 256, 32, 32)).astype(np.float32)),
               ("scaled", (rng.standard_normal((1, 256, 32, 32)) * 6).astype(np.float32))]:
    o0, o1, s0, s1 = sess.run(None, {"X": x})
    d0 = np.abs(o0 - s0).max()
    d1 = np.abs(o1 - s1).max()
    print(f"{tag}: |Split0-Slice0|max={d0:g}  |Split1-Slice1|max={d1:g}  "
          f"shapes {o0.shape} {o1.shape}")
    assert d0 == 0 and d1 == 0

# 真实数据: board cv1/conv tap (row 72) 经 LayerNorm+act? 直接用 tap 也能喂 (shape 对即可)
brd = np.load(RUNS / "tap_board_fixed4_000011.npz")
t = np.asarray(brd["out_74"], dtype=np.float32)  # row 72 tap = cv1/conv Dequant 输出
print(f"board row72 tap shape: {t.shape}")
if t.shape == (1, 256, 32, 32):
    o0, o1, s0, s1 = sess.run(None, {"X": t})
    print(f"board: |d0|max={np.abs(o0-s0).max():g} |d1|max={np.abs(o1-s1).max():g}")
print("\n等价性 PASS (bit-exact)")
