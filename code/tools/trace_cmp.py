# -*- coding: utf-8 -*-
"""embeddings 内部 8 张量逐点对比：误差从哪个算子开始出现。"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"

NAMES = ["Transpose(patch)", "Concat(+cls)", "Add(+posembed)", "Slice(cls行)",
         "Slice_1(patch)", "Reshape_2(4窗口)", "Tile(cls×4)", "Concat_1(最终)"]


def main():
    board = np.load(D / "trace_out_board.npz")
    ref = np.load(D / "emb_trace_ref.npz")
    print(f"{'#':>2} {'张量':>18} {'形状':>16} {'max|diff|':>11} {'mean|diff|':>11} {'cos':>9} {'SNR(dB)':>8}")
    for i, name in enumerate(NAMES):
        b = board[f"out_{i}"].astype(np.float64).ravel()
        r = ref[f"out_{i}"].astype(np.float64).ravel()
        diff = np.abs(b - r)
        rmse = np.sqrt(np.mean((b - r) ** 2))
        snr = 20 * np.log10(np.std(r) / max(rmse, 1e-12))
        cos = np.dot(b, r) / (np.linalg.norm(b) * np.linalg.norm(r) + 1e-12)
        shape = str(board[f"out_{i}"].shape)
        print(f"{i:>2} {name:>18} {shape:>16} {diff.max():11.4e} {diff.mean():11.4e} {cos:9.6f} {snr:8.1f}")


if __name__ == "__main__":
    main()
