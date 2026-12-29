# -*- coding: utf-8 -*-
"""检查 7 条异常链:
1. b 的行结构: 每行减行均值后的残差能量 / 总能量 (若极小 -> 板上输出是常数模式,
   之前的高相关是 colsum/bq 常数向量主导的假象)
2. X 的上游: int8 图里 X 的生产者链 (Dequant 输出名), 该名是否在 tap 名单 ->
   若在, 打印它的 board corr; 若不在, 标注"上游未被 tap 监控"
"""
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx"
META = RUNS / "tap_meta.json"

TARGETS = [
    "/transformer/enc_out_bbox_embed.0/layers.1/Add_output_0",
    "/transformer/decoder/ref_point_head/layers.1/Add_output_0",
    "/transformer/decoder/layers.0/linear2/Add_output_0",
    "/transformer/enc_output.0/Add_output_0",
    "/transformer/enc_out_class_embed.0/Add_output_0",
    "/transformer/decoder/layers.0/cross_attn/value_proj/Add_output_0",
    "/transformer/decoder/layers.1/cross_attn/sampling_offsets/Add_output_0",
]

m = onnx.load(str(SRC))
g = m.graph
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        if o:
            prod[o] = n

meta = json.loads(META.read_text())
taps = meta["taps"]
board = np.load(RUNS / "tap_board_000011.npz")
fp = np.load(RUNS / "tap_fp32_000011.npz")
tap_idx = {t["tap"]: i for i, t in enumerate(taps)}


def chain_of(tap):
    """tap(Dequant 输出) -> Quant 输入 (该链的 fp32 输入名)"""
    dq = prod.get(tap)
    prev = prod.get(dq.input[0])
    calc = None
    if prev.op_type == "Add":
        ins = prev.input
        calc = prod.get(ins[0]) or prod.get(ins[1])
    else:
        calc = prev
    return calc.input[0] if calc is not None else None


for tgt in TARGETS:
    i = tap_idx[tgt]
    b = np.asarray(board[f"out_{i + 2}"], dtype=np.float64)
    f = np.asarray(fp[tgt], dtype=np.float64)
    # 1) 行结构
    b2 = b.reshape(-1, b.shape[-1])
    f2 = f.reshape(-1, f.shape[-1])
    row_mean = b2.mean(axis=0, keepdims=True)
    res_en = float(((b2 - row_mean) ** 2).sum())
    tot_en = float((b2 ** 2).sum()) + 1e-30
    f_res = float(((f2 - f2.mean(axis=0, keepdims=True)) ** 2).sum()) / (float((f2 ** 2).sum()) + 1e-30)
    corr_rowmean = float(np.corrcoef(row_mean.ravel(), f2.mean(axis=0).ravel())[0, 1])
    # 2) X 上游
    xname = chain_of(tgt)
    xprod = prod.get(xname)
    upstream = []
    cur = xname
    for _ in range(4):
        n = prod.get(cur)
        if n is None:
            break
        upstream.append(f"{n.op_type}:{cur[:60]}")
        if n.op_type == "AscendDequant":
            break
        cur = n.input[0]
    # X 是否是某 tap (即被监控)
    in_tap = xname in tap_idx
    corr_up = "n/a"
    if in_tap:
        j = tap_idx[xname]
        bv = np.asarray(board[f"out_{j + 2}"], dtype=np.float64).ravel()
        fv = np.asarray(fp[xname], dtype=np.float64).ravel()
        if bv.size == fv.size and bv.std() > 0:
            corr_up = f"{np.corrcoef(bv, fv)[0, 1]:.4f}"
    print("=" * 100)
    print(f"[{tgt}]")
    print(f"  b 行残差能量比={res_en / tot_en:.4f} (fp32 对照 {f_res:.4f}) "
          f"行均值 corr(b_rm, f_rm)={corr_rowmean:+.4f}")
    print(f"  X = {xname}")
    print(f"  X 上游链: {' <- '.join(upstream) if upstream else 'graph input/initializer'}")
    print(f"  X 在 tap 名单: {in_tap} (board corr={corr_up})")
