# -*- coding: utf-8 -*-
"""tokenizer 修复：把 patch_embeddings 的 Reshape→Transpose(0,2,1) 改写为
Transpose(0,2,3,1)→Reshape，绕开板上错排的数据搬运内核。

原：Conv(1,384,32,32) → Reshape(1,384,1024) → Transpose(perm=[0,2,1]) → (1,1024,384)
新：Conv(1,384,32,32) → Transpose(perm=[0,2,3,1]) → (1,32,32,384) → Reshape(1,1024,384)

数学上逐位等价（纯数据重排），但算子序列不同， hopefully 命中不同的 NPU 内核。
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "export_unfold_nano" / "rfdetr-nano.onnx"  # gather 版 512
OUT = CODE / "runs" / "split_nano"
IN_NPZ = CODE / "runs" / "dump_nano" / "in.npz"


def main():
    m = onnx.load(str(SRC))
    g = m.graph
    nodes = list(g.node)

    rn = next(n for n in nodes if n.name.endswith("/patch_embeddings/Reshape"))
    tn = next(n for n in nodes if n.name.endswith("/patch_embeddings/Transpose")
              and n.input[0] == rn.output[0])
    assert rn.input[0].endswith("/projection/Conv_output_0"), rn.input[0]
    conv_out = rn.input[0]
    down_name = tn.output[0]  # 下游 Concat 消费的张量名

    # 确认 Transpose 的 perm 是 [0,2,1]
    perm = next(a for a in tn.attribute if a.name == "perm")
    assert list(perm.ints) == [0, 2, 1], list(perm.ints)
    # 确认 Reshape 输出只被 Transpose 消费、Conv 输出的其他消费者
    cons_of_conv = [n for n in nodes if conv_out in n.input]
    print(f"Conv 输出消费者: {[n.name.split('/')[-1] for n in cons_of_conv]}")

    # 新节点
    t2_out = "tokfix/transpose_out"
    t2 = helper.make_node("Transpose", [conv_out], [t2_out],
                          perm=[0, 2, 3, 1], name="tokfix/Transpose_NHWC")
    shape_init = numpy_helper.from_array(np.array([1, 1024, 384], dtype=np.int64),
                                         name="tokfix/shape")
    r2 = helper.make_node("Reshape", [t2_out, "tokfix/shape"], [down_name],
                          name="tokfix/Reshape_tokens")

    # 替换：删旧 Reshape/Transpose，在 Conv 后插入新对
    new_nodes = []
    for n in nodes:
        if n.name in (rn.name, tn.name):
            continue
        new_nodes.append(n)
        if n.name.endswith("/projection/Conv"):
            new_nodes.extend([t2, r2])
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.append(shape_init)

    fixed = OUT / "rfdetr-nano-tokfix.onnx"
    onnx.save(m, str(fixed))
    print(f"[done] 写出 {fixed.name}（{len(new_nodes)} 节点）")

    # ORT 等价验证：dets/labels 应逐位一致
    so = ort.SessionOptions()
    so.log_severity_level = 3
    x = np.load(IN_NPZ)["x"].astype(np.float32)
    outs = {}
    for tag, path in (("orig", SRC), ("tokfix", fixed)):
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        outs[tag] = sess.run(names, {"input": x})
    for i, name in enumerate(names):
        d = np.abs(outs["orig"][i] - outs["tokfix"][i]).max()
        print(f"[verify] {name}: max|diff| = {d:.3e}")
    assert all(np.abs(outs["orig"][i] - outs["tokfix"][i]).max() < 1e-5 for i in range(len(names))), "等价验证失败"


if __name__ == "__main__":
    main()
