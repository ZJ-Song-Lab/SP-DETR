# -*- coding: utf-8 -*-
"""混沌二式：t_emb -> t_proj 段（DINOv2 12 层 encoder + projector stages.0）定位。
切 t_emb 为图输入，喂板上真实 t_emb，本地 fp32 跑该段，对比板上 t_proj。

判据（000011.jpg）:
  A. 喂参考 t_emb -> t_proj 应与全图参考一致（sanity）
  B. 喂板上 t_emb:
     - 本地 t_proj ≈ 板上 t_proj（MAE~0.039）-> 段内无结构 bug，是 12 层对输入噪声的混沌放大
     - 本地 t_proj 远小于板上       -> 段内算子有额外板端噪声，需三轮 encoder 内部 tap

数据源: tap_ref.npz 键为 t_emb/t_proj；tap_out.npz 键为 out_2(t_emb)/out_3(t_proj)
"""
import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

TAP1 = r"code\runs\atlas_m1_fp16\rfdetr_nano_tap.onnx"
REF1 = r"code\runs\atlas_m1_fp16\tap_ref.npz"
BOARD = r"code\runs\atlas_m1_fp16\tap_out.npz"
PARTIAL = r"code\runs\atlas_m1_fp16\rfdetr_enc_partial.onnx"

T_IN = "/backbone/backbone.0/encoder/encoder/embeddings/Concat_1_output_0"          # t_emb
T_OUT = "/backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1_output_0"   # t_proj


def build_partial(shape_in):
    m = onnx.load(TAP1)
    g = m.graph
    n_orig = len(g.node)
    producers = {o: n for n in g.node for o in n.output}
    # 反向可达性剪枝：从 t_proj 反向收集；t_emb 视为边界（成为图输入）
    need_nodes, frontier = set(), [T_OUT]
    while frontier:
        t = frontier.pop()
        if t == T_IN:
            continue
        n = producers.get(t)
        if n is None or id(n) in need_nodes:
            continue
        need_nodes.add(id(n))
        frontier.extend(n.input)
    keep = [n for n in g.node if id(n) in need_nodes]
    init_names = {i.name for i in g.initializer}
    ext = sorted({t for n in keep for t in n.input
                  if t not in producers and t not in init_names})
    del g.node[:]
    g.node.extend(keep)
    del g.input[:]
    g.input.append(helper.make_tensor_value_info(T_IN, onnx.TensorProto.FLOAT, shape_in))
    del g.output[:]
    g.output.append(helper.make_tensor_value_info(T_OUT, onnx.TensorProto.FLOAT, None))
    onnx.save(m, PARTIAL)
    print(f"[done] 剪枝: {len(keep)}/{n_orig} 节点; 仍被消费原输入: {ext}")


def main():
    ref = np.load(REF1)
    board = np.load(BOARD)
    ref_emb = ref["t_emb"].astype(np.float32)
    board_emb = board["out_2"].astype(np.float32)
    build_partial(list(ref_emb.shape))
    sess = ort.InferenceSession(PARTIAL, providers=["CPUExecutionProvider"])
    name_in = sess.get_inputs()[0].name
    print(f"[info] 输入 {name_in} {list(ref_emb.shape)} -> t_proj")

    # A. sanity：喂参考 t_emb，应与全图参考 t_proj 一致
    got_ref = sess.run(None, {name_in: ref_emb})[0]
    d = np.abs(got_ref.astype(np.float64) - ref["t_proj"].astype(np.float64))
    print(f"[A sanity] 本地(参考t_emb) vs 全图参考 t_proj: MAE={d.mean():.3e} max={d.max():.3e}")

    # B. 混沌：喂板上 t_emb（含 NPU 噪声）
    got_board = sess.run(None, {name_in: board_emb})[0]
    r = ref["t_proj"].astype(np.float64)
    b = board["out_3"].astype(np.float64)
    gb = got_board.astype(np.float64)
    for tag, x in [("本地(噪)vs参考", gb - r), ("板vs参考", b - r), ("本地(噪)vs板", gb - b)]:
        dd = np.abs(x)
        print(f"[B] t_proj {tag}: MAE={dd.mean():.4f} max={dd.max():.4f} "
              f"(>1e-3 比例 {(dd > 1e-3).mean():.2%})")
    dn = np.abs(board_emb.astype(np.float64) - ref_emb.astype(np.float64))
    print(f"[info] 输入 t_emb 噪声: MAE={dn.mean():.4f} max={dn.max():.4f} "
          f"(>1e-3 比例 {(dn > 1e-3).mean():.2%})")


if __name__ == "__main__":
    main()
