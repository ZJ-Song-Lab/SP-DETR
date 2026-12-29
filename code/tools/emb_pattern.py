# -*- coding: utf-8 -*-
"""分析 emb 输出误差的结构模式：是数值噪声还是 token 错位/交换。

检验：
1. 按 4 个视图分组统计 diff
2. 按 token 位置统计 diff（cls? 边界?）
3. 平移假设：board[:, i+k, :] 是否与 ref[:, i, :] 对齐（roll/shift 错位）
"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"


def main():
    board = np.load(D / "emb_out_board.npz")["out_0"].astype(np.float64)  # (4,257,384)
    ref = np.load(D / "emb_layer0_ref.npz")["out_0"].astype(np.float64)

    diff = np.abs(board - ref)
    print("== 按视图 (dim0) ==")
    for v in range(4):
        d = diff[v]
        print(f"  view{v}: max={d.max():.4e} mean={d.mean():.4e} 偏差元素(|d|>0.01)占比={np.mean(d>0.01):.2%}")

    print("\n== 按 token 位置 (dim1) 前 20 个 diff 最大的位置 ==")
    pos = diff.max(axis=(0, 2))
    order = np.argsort(-pos)[:20]
    for i in order:
        print(f"  pos {i:3d}: max={pos[i]:.4e}")

    # 位置 0 是 cls？
    print(f"\ncls(pos0): max={pos[0]:.4e}  patch(pos1..): max={pos[1:].max():.4e}")

    print("\n== 平移/循环错位检验（对 view0）==")
    b0, r0 = board[0], ref[0]
    for k in range(-8, 9):
        if k == 0:
            continue
        if k > 0:
            bb, rr = b0[k:], r0[:-k]
        else:
            bb, rr = b0[:k], r0[-k:]
        if bb.size == 0:
            continue
        m = np.abs(bb - rr).max()
        print(f"  shift {k:+d}: max|board[i+k]-ref[i]| = {m:.4e}")
    print(f"  shift  0: max = {np.abs(b0 - r0).max():.4e}")


if __name__ == "__main__":
    main()
