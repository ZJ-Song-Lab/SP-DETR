# -*- coding: utf-8 -*-
"""Gather 化 token 化（2 号修复）trace 验证：板上 dump vs 本地 ref 逐点对比。

判据：out_0（原 Transpose 位，现由 Reshape(Gather) 产出）应从 1.44/13.4dB
恢复到 fp16 正常水平（~1e-3/60dB+）。
"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"

NAMES = ["Gather(patch)", "Concat(+cls)", "Add(+posembed)", "Slice(cls行)",
         "Slice_1(patch)", "Reshape_2(4窗口)", "Tile(cls×4)", "Concat_1(最终)"]


def main():
    board = np.load(D / "traceg_out_board.npz")
    ref = np.load(D / "emb_trace_gather_ref.npz")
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

    # 关键判据
    b0 = board["out_0"].astype(np.float64).ravel()
    r0 = ref["out_0"].astype(np.float64).ravel()
    d0 = np.abs(b0 - r0)
    bad = (d0 > 0.05)
    print(f"\n[out_0 污染元素] {bad.sum()}/{bad.size} ({100*bad.mean():.3f}%)  修复前: 7900/393216 (2.009%)")
    verdict = "PASS: 错排消失" if bad.sum() < 100 and d0.max() < 0.01 else "FAIL: 仍存在错排"
    print(f"[verdict] {verdict}  max|diff|={d0.max():.4e}")


if __name__ == "__main__":
    main()
