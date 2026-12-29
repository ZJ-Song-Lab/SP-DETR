# -*- coding: utf-8 -*-
"""列出 embeddings 子图的节点与关键中间张量。"""
from pathlib import Path

import onnx

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "export_unfold_nano" / "rfdetr-nano.onnx"


def main():
    m = onnx.load(str(SRC))
    nodes = list(m.graph.node)
    # embeddings 节点：名字含 /embeddings/ 且在 layer.0 之前
    emb_nodes = [n for n in nodes if "/embeddings/" in n.name
                 and nodes.index(n) < next(i for i, n in enumerate(nodes) if "/layer.0/" in n.name)]
    print(f"embeddings 节点数: {len(emb_nodes)}")
    for n in emb_nodes:
        print(f"  {n.op_type:>16}  {n.name}")
    # 层内张量（可用于进一步二分的输出点）
    print("\n层内中间张量（非 initializer 输出）:")
    for n in emb_nodes:
        for o in n.output:
            if not o.startswith("onnx::"):
                print(f"  {o}")


if __name__ == "__main__":
    main()
