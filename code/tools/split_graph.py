# -*- coding: utf-8 -*-
"""子图二分定位: 把 RF-DETR ONNX 切成 backbone 段与 transformer+head 段。

用法:
    python tools/split_graph.py            # 只打印切分点分析
    python tools/split_graph.py --cut      # 生成两个子图 ONNX + 段A 参考特征 npz
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnx.utils

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "export_unfold_nano" / "rfdetr-nano.onnx"
OUT = CODE / "runs" / "split_nano"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", action="store_true")
    ap.add_argument("--x", default=str(CODE / "runs" / "dump_nano" / "in.npz"))
    a = ap.parse_args()

    m = onnx.load(str(SRC))
    nodes = list(m.graph.node)

    # 拓扑序里第一个 /transformer 节点 = backbone/transformer 边界
    cut_i = next(i for i, n in enumerate(nodes) if n.name.startswith("/transformer"))
    backbone_nodes = nodes[:cut_i]
    print(f"切分点: 节点 {cut_i} / {len(nodes)}  ({nodes[cut_i].name})")

    produced = set()
    for n in backbone_nodes:
        produced.update(n.output)
    graph_inputs = {i.name for i in m.graph.input}
    cut_tensors = []
    for n in nodes[cut_i:]:
        for inp in n.input:
            if inp in produced and inp not in graph_inputs and inp not in cut_tensors:
                cut_tensors.append(inp)
    print(f"跨边界 tensor ({len(cut_tensors)}):")
    for t in cut_tensors:
        print("  ", t)

    if not a.cut:
        return

    OUT.mkdir(parents=True, exist_ok=True)
    graph_out = [o.name for o in m.graph.output]
    print("图输出:", graph_out)

    # 段A: 原输入 -> backbone 输出
    part_a = str(OUT / "part_backbone.onnx")
    onnx.utils.extract_model(str(SRC), part_a, ["input"], cut_tensors)
    # 段B: backbone 输出 -> 最终输出
    part_b = str(OUT / "part_transformer.onnx")
    onnx.utils.extract_model(str(SRC), part_b, cut_tensors, graph_out)
    print(f"[cut] 段A -> {part_a}")
    print(f"[cut] 段B -> {part_b}")

    # ORT 跑段A 得参考特征
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    x = np.load(a.x)["x"]
    sess = ort.InferenceSession(part_a, so, providers=["CPUExecutionProvider"])
    feats = sess.run(None, {"input": x})
    saved = {}
    for name, f in zip([o.name for o in sess.get_outputs()], feats):
        print(f"  {name}: {f.shape} {f.dtype}")
        saved[name] = f  # 保持原 dtype（int64 常量不能转 float）
    np.savez(str(OUT / "feats_ref.npz"), **saved)
    print(f"[cut] 段A 参考特征 -> {OUT / 'feats_ref.npz'}")


if __name__ == "__main__":
    main()
