# -*- coding: utf-8 -*-
"""打印 embeddings 关键节点的输入来源（initializer / 上游节点）。"""
from pathlib import Path

import onnx
from onnx import numpy_helper

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "export_unfold_nano" / "rfdetr-nano.onnx"

FOCUS = {"Mul", "Equal", "Where", "Expand", "Concat", "Add",
         "Slice", "Slice_1", "Reshape", "Reshape_1", "Reshape_2",
         "Transpose", "Tile", "Concat_1", "Cast", "ConstantOfShape",
         "ConstantOfShape_1", "Expand_1"}


def main():
    m = onnx.load(str(SRC))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    prod = {}
    for n in m.graph.node:
        for o in n.output:
            prod[o] = n
    nodes = list(m.graph.node)
    emb = [n for n in nodes if "/embeddings/" in n.name
           and nodes.index(n) < next(i for i, x in enumerate(nodes) if "/layer.0/" in x.name)]
    for n in emb:
        short = n.name.split("/")[-1]
        if short not in FOCUS:
            continue
        print(f"\n[{n.op_type}] {short}")
        for i in n.input:
            if i in inits:
                a = inits[i]
                print(f"    in : {i}  <initializer {a.dtype} shape={a.shape} "
                      f"range=[{a.min():.4f},{a.max():.4f}]>" if a.size else f"    in : {i}  <initializer>")
            else:
                src = prod.get(i)
                srcname = src.name.split("/")[-1] if src else "?"
                print(f"    in : {i}  <- {srcname}")
        for o in n.output:
            print(f"    out: {o}")


if __name__ == "__main__":
    main()
