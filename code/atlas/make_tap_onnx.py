# -*- coding: utf-8 -*-
"""构造多 tap 输出 ONNX：把 backbone/decoder 各关键中间张量引出为额外输出，
用于板上 ATC 转换后逐层对比数值，定位第一个发散层。

用法: python make_tap_onnx.py [--round 1|2]
产物: code\runs\atlas_m1_fp16\rfdetr_nano_tap{N}.onnx
"""
import argparse

import onnx
from onnx import helper, shape_inference

SRC = r"code\remote_artifacts\output_nano_s13\onnx\rfdetr-nano.onnx"

# tap 名 -> 源节点名（其第 0 个输出作为新图输出）

# 第一轮：骨干/解码器宏观分层
TAPS1 = {
    "t_emb": "/backbone/backbone.0/encoder/encoder/embeddings/Concat_1",
    "t_proj": "/backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1",
    "t_dec0": "/transformer/decoder/layers.0/norm3/LayerNormalization",
    "t_dec1": "/transformer/decoder/layers.1/norm3/LayerNormalization",
    "t_out": "/transformer/Concat_4",
}

# 第二轮：解剖 t_proj(0.039) -> t_dec0(0.63) 的 16 倍跳变（decoder 入口 + layer0 内部）
# GridSample(bilinear, zeros, align_corners=0) 是结构性头号嫌疑
TAPS2 = {
    "t_proj": "/backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1",
    "t_qpos": "/transformer/decoder/norm/LayerNormalization",
    "t_norm1": "/transformer/decoder/layers.0/norm1/LayerNormalization",
    "t_ca_off": "/transformer/decoder/layers.0/cross_attn/sampling_offsets/Add",
    "t_ca_w": "/transformer/decoder/layers.0/cross_attn/Softmax",
    "t_ca_grid": "/transformer/decoder/layers.0/cross_attn/GridSample",
    "t_ca_out": "/transformer/decoder/layers.0/cross_attn/output_proj/Add",
    "t_dec0": "/transformer/decoder/layers.0/norm3/LayerNormalization",
    "t_dec1": "/transformer/decoder/layers.1/norm3/LayerNormalization",
    "t_out": "/transformer/Concat_4",
}
ROUNDS = {1: (TAPS1, r"code\runs\atlas_m1_fp16\rfdetr_nano_tap.onnx"),
          2: (TAPS2, r"code\runs\atlas_m1_fp16\rfdetr_nano_tap2.onnx")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1, choices=ROUNDS)
    a = ap.parse_args()
    taps, dst = ROUNDS[a.round]
    m = onnx.load(SRC)
    g = m.graph
    mi = shape_inference.infer_shapes(m)
    vi = {v.name: v for v in list(mi.graph.value_info) + list(mi.graph.output)}
    nodemap = {n.name: n for n in g.node}
    for tname, nname in taps.items():
        node = nodemap[nname]
        out = node.output[0]
        if out in [o.name for o in g.output]:
            print(f"[skip] {tname}: {out} 已是图输出")
            continue
        if out in vi:
            g.output.append(vi[out])
            print(f"[tap] {tname}: {nname} -> {out} (shape 已推断)")
        else:
            g.output.append(helper.make_tensor_value_info(out, onnx.TensorProto.UNDEFINED, None))
            print(f"[tap] {tname}: {nname} -> {out} (shape 未推断, UNDEFINED)")
    onnx.save(m, dst)
    print(f"[done] {dst}, 图输出数 {len(g.output)}")


if __name__ == "__main__":
    main()
