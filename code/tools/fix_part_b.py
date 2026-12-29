# -*- coding: utf-8 -*-
"""把段B 的 4 个 int64 标量输入固化为 initializer，使其只剩特征图单输入。"""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

CODE = Path(__file__).resolve().parent.parent
PART_B = CODE / "runs" / "split_nano" / "part_transformer.onnx"
FEATS = CODE / "runs" / "split_nano" / "feats_ref.npz"

FEAT_NAME = "/backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1_output_0"


def main():
    m = onnx.load(str(PART_B))
    feats = np.load(str(FEATS))

    scalar_names = [i.name for i in m.graph.input if i.name != FEAT_NAME]
    init_names = {t.name for t in m.graph.initializer}
    for name in scalar_names:
        assert name not in init_names, f"{name} 已是 initializer"
        val = feats[name]
        m.graph.initializer.append(numpy_helper.from_array(val, name=name))
        print(f"固化 {name} = {val.tolist()}")
    keep = [i for i in m.graph.input if i.name == FEAT_NAME]
    del m.graph.input[:]
    m.graph.input.extend(keep)

    out = PART_B.with_name("part_transformer_fixed.onnx")
    onnx.save(m, str(out))
    print(f"-> {out}")
    m2 = onnx.load(str(out))
    print("新段B 输入:", [i.name for i in m2.graph.input], "节点数:", len(m2.graph.node))


if __name__ == "__main__":
    main()
