# -*- coding: utf-8 -*-
"""backbone 逐层输出提取：一次转换拿到 12 层 + 最终输出的误差增长曲线。

输出: runs/split_nano/layers.onnx（13 输出）+ layers_ref.npz（ORT 参考）
"""
from pathlib import Path

import numpy as np
import onnx
import onnx.utils

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "split_nano" / "part_backbone.onnx"
OUT = CODE / "runs" / "split_nano"
X = CODE / "runs" / "dump_nano" / "in.npz"


def main():
    m = onnx.load(str(SRC))
    nodes = list(m.graph.node)

    # 每层末节点 layer.N/Add_1 的输出 tensor
    out_names = []
    for n in nodes:
        nm = n.name
        if nm.endswith("/Add_1") and "/layer." in nm:
            out_names.append(n.output[0])
    final = [o.name for o in m.graph.output][0]
    out_names.append(final)
    assert len(out_names) == 13, out_names
    print("13 个输出: 12 层 + 最终")

    onnx.utils.extract_model(str(SRC), str(OUT / "layers.onnx"), ["input"], out_names)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(str(OUT / "layers.onnx"), so, providers=["CPUExecutionProvider"])
    x = np.load(str(X))["x"]
    outs = s.run(None, {"input": x})
    saved = {f"out_{i}": o for i, o in enumerate(outs)}
    np.savez(str(OUT / "layers_ref.npz"), **saved)
    for i, (name, o) in enumerate(zip(out_names, outs)):
        print(f"out_{i:2d} {o.shape} <- {name[-60:]}")


if __name__ == "__main__":
    main()
