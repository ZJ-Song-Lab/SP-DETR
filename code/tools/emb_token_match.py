# -*- coding: utf-8 -*-
"""token 级匹配：board 的每个 token 与 ref 全部 257 个 token 的余弦相似度。

- 若 board token i 最佳匹配 ref token i（cos>0.999）→ 内容对，只有数值噪声
- 若最佳匹配 ref token j != i → token 交换/错排（结构性 bug）
"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"


def main():
    board = np.load(D / "emb_out_board.npz")["out_0"].astype(np.float64)  # (4,257,384)
    ref = np.load(D / "emb_layer0_ref.npz")["out_0"].astype(np.float64)

    for v in range(4):
        b, r = board[v], ref[v]  # (257,384)
        bn = b / np.linalg.norm(b, axis=1, keepdims=True)
        rn = r / np.linalg.norm(r, axis=1, keepdims=True)
        sim = bn @ rn.T  # (257,257)
        best = sim.argmax(axis=1)
        self_cos = np.diag(sim)
        mismatch = np.where(best != np.arange(257))[0]
        print(f"view{v}: 自身cos min={self_cos.min():.4f} 中位={np.median(self_cos):.4f}; "
              f"错位数={len(mismatch)}/{257}")
        if len(mismatch) and len(mismatch) <= 40:
            for i in mismatch[:20]:
                print(f"    board token {i:3d} -> 最佳匹配 ref token {best[i]:3d} "
                      f"(cos={sim[i, best[i]]:.4f}, 自身cos={self_cos[i]:.4f})")
        # 每个错位 token 的通道级偏差
        if len(mismatch):
            i = mismatch[0]
            d = np.abs(b[i] - r[i])
            print(f"    例: token {i} 通道偏差 |d|>0.05 的通道数={np.sum(d>0.05)}/384, "
                  f"mean={d.mean():.4e}")

    # 汇总：按 token 统计 384 通道中 |d|>0.05 的通道数分布
    d = np.abs(board - ref)
    per_tok = (d > 0.05).sum(axis=2)  # (4,257)
    print(f"\n全 token 通道偏差>0.05 的通道数: 均值={per_tok.mean():.2f}, "
          f"max={per_tok.max()}, >64 通道的 token 数={np.sum(per_tok>64)}/1028")


if __name__ == "__main__":
    main()
