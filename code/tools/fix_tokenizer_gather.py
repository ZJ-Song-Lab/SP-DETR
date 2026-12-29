# -*- coding: utf-8 -*-
"""tokenizer 修复 2 号方案：Gather 化 token 化。

1 号方案（Transpose(0,2,3,1) 等价重排）已被 ATC 规范化回同一内核，板上输出逐位同原版，失败。
2 号方案：Conv(1,384,32,32) → Reshape(1,393216) → Gather(axis=1, 常量索引) → Reshape(1,1024,384)

索引语义（C-major 展平）：输出展平位置 i = t*384 + c ← 源位置 c*1024 + t
Gather 是显式数据收集内核（板上 gather-sampler 已证明其搬运正确），ATC 难以把它
模式匹配回 Transpose 数据搬运内核。

产出：
  runs/split_nano/rfdetr-nano-gathertok.onnx   完整修复模型（本地 ORT 逐位等价验证）
  runs/split_nano/emb_trace_gather.onnx        8 探针 trace 子图（供板上快速验证）
  runs/split_nano/emb_trace_gather_ref.npz     本地参考输出
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

CODE = Path(__file__).resolve().parent.parent
# 默认：原始 GridSample 版微调 ONNX（板上 0.4745 的源模型；从板上下载回本地）
# 注：gather 版（export_unfold_nano）自身在板上 transformer 段有更大破坏（labels diff 8.34
# vs 原版 2.99，单图即丢目标），修复必须建立在原始版上
# 2026-11-03: 加 --src/--out 参数化，用于把修复应用到新 checkpoint 导出（output_nano_s13）
DEFAULT_SRC = CODE / "runs" / "onnx_ssdd512_orig" / "rfdetr-nano-ssdd512.onnx"
DEFAULT_OUT = CODE / "runs" / "split_nano" / "rfdetr-nano-ssdd512-gathertok.onnx"
IN_NPZ = CODE / "runs" / "dump_nano" / "in.npz"

E = "/backbone/backbone.0/encoder/encoder/embeddings"
PROBE = [
    f"{E}/patch_embeddings/Transpose_output_0",   # 展平后的 patch tokens（修复后由 Reshape 产出，名不变）
    f"{E}/Concat_output_0",                        # +cls 拼接
    f"{E}/Add_output_0",                           # +位置编码
    f"{E}/Slice_output_0",                         # 窗口切片 A
    f"{E}/Slice_1_output_0",                       # 窗口切片 B
    f"{E}/Reshape_2_output_0",                     # 窗口 A 重排
    f"{E}/Tile_output_0",                          # 窗口 B 平铺
    f"{E}/Concat_1_output_0",                      # 最终输出
]

C, T = 384, 1024  # 通道数 / token 数（32×32）


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Gather 化 token 化修复（ATC 数据搬运错排绕开）")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="输入 ONNX")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="修复后 ONNX 输出路径")
    ap.add_argument("--no-trace", action="store_true", help="跳过 trace 子图生成")
    a = ap.parse_args()
    SRC, OUT = Path(a.src), Path(a.out)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    m = onnx.load(str(SRC))
    g = m.graph
    nodes = list(g.node)

    rn = next(n for n in nodes if n.name.endswith("/patch_embeddings/Reshape"))
    tn = next(n for n in nodes if n.name.endswith("/patch_embeddings/Transpose")
              and n.input[0] == rn.output[0])
    assert rn.input[0].endswith("/projection/Conv_output_0"), rn.input[0]
    conv_out = rn.input[0]
    down_name = tn.output[0]  # 下游 Concat 消费的张量名，保持不变

    perm = next(a for a in tn.attribute if a.name == "perm")
    assert list(perm.ints) == [0, 2, 1], list(perm.ints)
    cons = [n.name for n in nodes if conv_out in n.input]
    print(f"Conv 输出消费者: {cons}")

    # 常量索引：输出展平 i = t*384 + c ← 源位置 c*1024 + t
    i = np.arange(C * T, dtype=np.int64)
    t_arr, c_arr = i // C, i % C
    idx = (c_arr * T + t_arr).astype(np.int32)  # Gather indices 支持 int32

    inits = [
        numpy_helper.from_array(idx, name="tokfixg/indices"),
        numpy_helper.from_array(np.array([1, C * T], dtype=np.int64), name="tokfixg/shape_flat"),
        numpy_helper.from_array(np.array([1, T, C], dtype=np.int64), name="tokfixg/shape_tok"),
    ]
    r_flat = helper.make_node("Reshape", [conv_out, "tokfixg/shape_flat"],
                              ["tokfixg/flat_out"], name="tokfixg/Reshape_flat")
    gn = helper.make_node("Gather", ["tokfixg/flat_out", "tokfixg/indices"],
                          ["tokfixg/gathered"], axis=1, name="tokfixg/Gather")
    r_tok = helper.make_node("Reshape", ["tokfixg/gathered", "tokfixg/shape_tok"],
                             [down_name], name="tokfixg/Reshape_tokens")

    new_nodes = []
    for n in nodes:
        if n.name in (rn.name, tn.name):
            continue
        new_nodes.append(n)
        if n.name.endswith("/projection/Conv"):
            new_nodes.extend([r_flat, gn, r_tok])
    del g.node[:]
    g.node.extend(new_nodes)
    g.initializer.extend(inits)

    fixed = OUT
    onnx.save(m, str(fixed))
    print(f"[done] 写出 {fixed.name}（{len(new_nodes)} 节点，索引 {idx.nbytes/1e6:.1f}MB）")

    # 1) 完整模型 ORT 逐位等价验证
    so = ort.SessionOptions()
    so.log_severity_level = 3
    x = np.load(IN_NPZ)["x"].astype(np.float32)
    outs = {}
    for tag, path in (("orig", SRC), ("gathertok", fixed)):
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        outs[tag] = sess.run(names, {"input": x})
    for k, name in enumerate(names):
        d = np.abs(outs["orig"][k] - outs["gathertok"][k]).max()
        print(f"[verify] {name}: max|diff| = {d:.3e}")
        assert d < 1e-5, "等价验证失败"

    if a.no_trace:
        return
    # 2) 从修复版切 8 探针 trace 子图 + 本地参考输出（备板上复验用）
    sub = OUT.parent / (OUT.stem + "_trace.onnx")
    onnx.utils.extract_model(str(fixed), str(sub), ["input"], PROBE)
    sess = ort.InferenceSession(str(sub), so, providers=["CPUExecutionProvider"])
    outs_t = sess.run(None, {"input": x})
    np.savez(str(OUT.parent / (OUT.stem + "_trace_ref.npz")),
             **{f"out_{k}": o for k, o in enumerate(outs_t)})
    print(f"[done] {sub.name} + ref 已生成")
    for k, (name, o) in enumerate(zip(PROBE, outs_t)):
        print(f"out_{k} {str(o.shape):>20}  {name.split('/')[-1]}")


if __name__ == "__main__":
    main()
