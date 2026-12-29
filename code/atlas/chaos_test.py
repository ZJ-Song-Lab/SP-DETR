# -*- coding: utf-8 -*-
"""混沌实验：把 t_proj 切成图输入，用板上真实 t_proj（含 NPU 噪声）喂给本地 fp32 decoder。

判据（000011.jpg 单图）:
  A. 喂参考 t_proj -> 输出应与全图参考逐位一致（手术正确性 sanity）
  B. 喂板上 t_proj -> 对比板上真实 t_dec0/dets/labels:
     - 若本地 fp32 decoder 在噪声特征上复现板上发散 -> 纯噪声混沌放大，无结构 bug
     - 若本地 decoder 输出接近参考而板上发散     -> decoder 结构 bug（GridSample 等）

数据源:
  参考: tap2_ref.npz  out_2 (t_proj), out_0 (dets), out_1 (labels), out_3 (t_qpos), out_9 (t_dec0)
  板上: tap_out.npz   out_3 (t_proj), out_0 (dets), out_1 (labels), out_4 (t_dec0)
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort

TAP2 = r"code\runs\atlas_m1_fp16\rfdetr_nano_tap2.onnx"
PARTIAL = r"code\runs\atlas_m1_fp16\rfdetr_decoder_partial.onnx"
REF = r"code\runs\atlas_m1_fp16\tap2_ref.npz"
BOARD = r"code\runs\atlas_m1_fp16\tap_out.npz"
IMG_NPY = r"code\runs\atlas_m1_fp16\tap_input_board.npy"

TENSOR = "/backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1_output_0"
SHAPE = [1, 256, 32, 32]


def build_partial():
    m = onnx.load(TAP2)
    g = m.graph
    n_orig = len(g.node)
    # 目标输出：dets/labels + 全部 tap（去掉 t_proj 本身）
    want = [o.name for o in g.output if o.name != TENSOR]
    # 反向可达性剪枝：从目标输出反向收集所需节点；
    # t_proj 视为边界（将成为图输入），不追溯其生产者，否则会把整个 backbone 拉回来
    producers = {}
    for n in g.node:
        for o in n.output:
            producers[o] = n
    need_nodes, frontier = set(), list(want)
    while frontier:
        t = frontier.pop()
        if t == TENSOR:
            continue
        n = producers.get(t)
        if n is None or id(n) in need_nodes:
            continue
        need_nodes.add(id(n))
        frontier.extend(n.input)
    keep = [n for n in g.node if id(n) in need_nodes]
    # 仍被消费的原 graph 输入（initializer 自动保留在 g.initializer，不算）
    init_names = {i.name for i in g.initializer}
    ext = sorted({t for n in keep for t in n.input
                  if t not in producers and t not in init_names})
    if any(producers.get(TENSOR) is n for n in keep):
        print("[warn] t_proj 生产节点仍被保留（其另一输出被消费），可能 Duplicate definition")
    del g.node[:]
    g.node.extend(keep)
    keep_in = [i for i in g.input if i.name in set(ext)]
    del g.input[:]
    g.input.extend(keep_in)
    g.input.append(helper.make_tensor_value_info(TENSOR, onnx.TensorProto.FLOAT, SHAPE))
    outs = [o for o in g.output if o.name != TENSOR]
    del g.output[:]
    g.output.extend(outs)
    onnx.save(m, PARTIAL)
    print(f"[done] 剪枝: 保留节点 {len(keep)}/{n_orig}")
    print(f"[info] 仍被消费的原输入: {ext}")


def top10_overlap(a, b):
    """两组 (score,query) 前 10 重合率。"""
    sa = np.argsort(a)[::-1][:10]
    sb = np.argsort(b)[::-1][:10]
    return len(set(sa) & set(sb))


def compare(tag, got, ref, board=None):
    """got/ref/board: dict name->array；board 可缺省（板上无该 tap 时只对参考）"""
    for k in got:
        g, r = got[k], ref[k]
        d = np.abs(g.astype(np.float64) - r.astype(np.float64))
        print(f"  [{tag}] {k}: 本地(噪)vs参考 MAE={d.mean():.4f} max={d.max():.4f}")
        if board is not None:
            db = np.abs(board[k].astype(np.float64) - r.astype(np.float64))
            d2 = np.abs(g.astype(np.float64) - board[k].astype(np.float64))
            print(f"        板vs参考  MAE={db.mean():.4f} max={db.max():.4f} | "
                  f"本地(噪)vs板 MAE={d2.mean():.4f} max={d2.max():.4f}")


def main():
    build_partial()
    sess = ort.InferenceSession(PARTIAL, providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    names = [o.name for o in sess.get_outputs()]
    print("[info] 部分图输入:", [(i.name, list(i.shape)) for i in ins])
    print("[info] 部分图输出数:", len(names))

    ref = np.load(REF)
    board = np.load(BOARD)
    ref_tp = ref["out_2"].astype(np.float32)      # t_proj（tap2 参考）
    board_tp = board["out_3"].astype(np.float32)  # t_proj（板上一轮 dump）
    x_img = np.load(IMG_NPY)  # 与板上逐位一致的预处理输入（decoder 若仍消费图输入则喂它）

    def run(tp):
        feed = {i.name: (tp if i.name == TENSOR else x_img) for i in ins}
        outs = sess.run(None, feed)
        return dict(zip(names, outs))

    # A. sanity：喂参考 t_proj，应与全图参考一致
    got_ref = run(ref_tp)
    ok = np.abs(got_ref[names[0]].astype(np.float64) - ref["out_0"].astype(np.float64)).max()
    print(f"[A sanity] 本地decoder(参考t_proj) vs 全图参考 dets max diff = {ok:.2e}")

    # B. 混沌：喂板上 t_proj（含 NPU 噪声）
    got_board = run(board_tp)
    dec0_name = next(n for n in names if "norm3" in n and "layers.0" in n)
    qpos_name = next((n for n in names if "decoder/norm" in n), None)
    print("\n[B chaos] 喂板上 t_proj（NPU 噪声特征）-> 本地 fp32 decoder")
    compare("dets", {"dets": got_board[names[0]][0]},
            {"dets": ref["out_0"][0]}, {"dets": board["out_0"][0]})

    def lab(a):  # labels 主类 logit（col0）
        return a[0][:, 0]

    compare("label_logit", {"lab": lab(got_board[names[1]])},
            {"lab": lab(ref["out_1"])}, {"lab": lab(board["out_1"])})
    compare("t_dec0", {"d0": got_board[dec0_name][0]},
            {"d0": ref["out_9"][0]}, {"d0": board["out_4"][0]})
    if qpos_name:
        compare("t_qpos", {"q": got_board[qpos_name][0]}, {"q": ref["out_3"][0]})

    r_lab, b_lab, g_lab = lab(ref["out_1"]), lab(board["out_1"]), lab(got_board[names[1]])
    print(f"\n[top10 重合] 参考 vs 板上: {top10_overlap(r_lab, b_lab)}/10, "
          f"参考 vs 本地(噪): {top10_overlap(r_lab, g_lab)}/10, "
          f"板上 vs 本地(噪): {top10_overlap(b_lab, g_lab)}/10")


if __name__ == "__main__":
    main()
