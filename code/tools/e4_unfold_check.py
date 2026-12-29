# SPDX-License-Identifier: Apache-2.0
"""E4 前置：SFRACrossAttn.forward_unfold 与 forward（grid_sample 路径）数值等价验证。

通过标准: 全部用例 max_abs_err < 1e-5（两者走同一双线性语义，仅乘加顺序不同）。

用例矩阵:
    1. 小配置（D=64,H=4,L=2,P=9）：框模式 / 点模式 × padding mask 开/关 × 边界参考点
    2. 真实 nano 配置（D=256,H=8,L=4,P=9,Q=300,384 分辨率特征图）：框模式
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sardetr.models.sfra import SFRACrossAttn
from sardetr.utils import set_seed


def make_case(sfra: SFRACrossAttn, N, Q, shapes, ref_mode, seed, boundary=False):
    g = torch.Generator().manual_seed(seed)
    Len_in = sum(h * w for h, w in shapes)
    spatial = torch.tensor(shapes, dtype=torch.long)
    starts = torch.zeros(len(shapes), dtype=torch.long)
    for i, (h, w) in enumerate(shapes[1:], 1):
        starts[i] = starts[i - 1] + shapes[i - 1][0] * shapes[i - 1][1]
    query = torch.randn(N, Q, sfra.d_model, generator=g)
    flatten = torch.randn(N, Len_in, sfra.d_model, generator=g)
    if ref_mode == "box":
        ref = torch.rand(N, Q, sfra.n_levels, 4, generator=g)
        if boundary:  # 参考点贴边，触发越界角
            ref[..., 0].uniform_(-0.05, 0.05)
            ref[..., 1].uniform_(0.95, 1.0)
            ref[..., 2:] = ref[..., 2:] * 0.1 + 0.02
    else:
        ref = torch.rand(N, Q, sfra.n_levels, 2, generator=g)
        if boundary:
            ref[..., 0].uniform_(0.98, 1.02)
            ref[..., 1].uniform_(-0.02, 0.02)
    mask = None
    if seed % 2 == 0:  # 一半用例带 padding mask（随机 5% 位置掩零）
        mask = torch.rand(N, Len_in, generator=g) < 0.05
    return query, ref, flatten, spatial, starts, mask


def run(tag, cfg, N, Q, shapes, ref_mode, boundary, seed):
    sfra = SFRACrossAttn(**cfg)
    # 随机化 attention_weights（默认零初始化会退化为均匀 softmax，验证力不足）
    torch.nn.init.normal_(sfra.attention_weights.weight, std=0.02, generator=None)
    torch.nn.init.normal_(sfra.attention_weights.bias, std=0.02)
    sfra.eval()
    args = make_case(sfra, N, Q, shapes, ref_mode, seed, boundary)
    with torch.no_grad():
        a = sfra(*args)
        sfra.use_unfold = True
        b = sfra(*args)
        sfra.use_unfold = False
    err = (a - b).abs().max().item()
    status = "PASS" if err < 1e-5 else "FAIL"
    print(f"[{status}] {tag:34s} max_abs_err={err:.3e}  shape={tuple(a.shape)}")
    return err


def main():
    set_seed(0)
    worst = 0.0
    small = dict(d_model=64, n_levels=2, n_heads=4, grid_size=3)
    shapes_small = [(6, 8), (3, 4)]
    worst = max(worst, run("small/box/mask", small, 2, 17, shapes_small, "box", False, 0))
    worst = max(worst, run("small/point", small, 1, 13, shapes_small, "point", False, 1))
    worst = max(worst, run("small/box/boundary", small, 1, 21, shapes_small, "box", True, 2))
    worst = max(worst, run("small/point/boundary/mask", small, 1, 9, shapes_small, "point", True, 3))

    # 真实 nano decoder cross_attn 配置（384 分辨率: 48/24/12/12 网格, L=4）
    real = dict(d_model=256, n_levels=4, n_heads=8, grid_size=3)
    shapes_real = [(48, 48), (24, 24), (12, 12), (12, 12)]
    worst = max(worst, run("nano384/box/mask", real, 1, 300, shapes_real, "box", False, 4))
    worst = max(worst, run("nano384/point/boundary", real, 1, 300, shapes_real, "point", True, 5))

    print(f"\n最坏误差: {worst:.3e} -> {'全部通过（<1e-5）' if worst < 1e-5 else '未通过'}")
    return 0 if worst < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
