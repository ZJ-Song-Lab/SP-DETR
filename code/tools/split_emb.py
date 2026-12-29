# -*- coding: utf-8 -*-
"""切出 embeddings 输出 + layer.0 输出，定位误差进入点。

embeddings 子图（Conv PatchEmbed + 位置编码）的输出是 /layer.0 的输入。
对比板上 vs ORT：
  - emb 干净、layer0 偏  -> 误差在 layer.0 内部算子
  - emb 已偏             -> 误差在 PatchEmbed Conv / 位置编码（gather/插值）
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "export_unfold_nano" / "rfdetr-nano.onnx"
OUT = CODE / "runs" / "split_nano"
IN_NPZ = CODE / "runs" / "dump_nano" / "in.npz"


def main():
    m = onnx.load(str(SRC))
    nodes = list(m.graph.node)
    # layer.0 的所有节点
    l0_nodes = [n for n in nodes if "/layer.0/" in n.name]
    assert l0_nodes, "找不到 layer.0 节点"
    # layer.0 输入 = 被 layer.0 节点消费、但不是 layer.0 节点产出、也不是图输入
    l0_prod = {o for n in l0_nodes for o in n.output}
    graph_in = {i.name for i in m.graph.input}
    outer = {i for n in l0_nodes for i in n.input
             if i not in l0_prod and i not in graph_in}
    # 其中形状为 token 序列的（非标量/形状张量）
    vi = {v.name: v for v in list(m.graph.value_info) + list(m.graph.output)}
    cand = [t for t in outer if vi.get(t) is not None and len(vi[t].type.tensor_type.shape.dim) >= 3]
    print(f"layer.0 层外输入候选: {sorted(outer)}")
    emb_out = sorted(cand)[0] if cand else sorted(outer)[0]
    print(f"embeddings 输出: {emb_out}")
    l0_out = [n.output[0] for n in l0_nodes if n.name.endswith("/Add_1")][0]

    sub = OUT / "emb_layer0.onnx"
    onnx.utils.extract_model(str(SRC), str(sub), ["input"], [emb_out, l0_out])

    # ORT 参考
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(sub), so, providers=["CPUExecutionProvider"])
    x = np.load(IN_NPZ)["x"].astype(np.float32)
    outs = sess.run(None, {"input": x})
    np.savez(str(OUT / "emb_layer0_ref.npz"), out_0=outs[0], out_1=outs[1])
    print(f"emb:  {outs[0].shape} 绝对值范围 [{np.abs(outs[0]).min():.3e}, {np.abs(outs[0]).max():.3e}]")
    print(f"layer0: {outs[1].shape} 绝对值范围 [{np.abs(outs[1]).min():.3e}, {np.abs(outs[1]).max():.3e}]")
    print(f"[done] {sub.name} + emb_layer0_ref.npz")


if __name__ == "__main__":
    main()
