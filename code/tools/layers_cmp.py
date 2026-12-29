# -*- coding: utf-8 -*-
"""逐层对比：板上 layers.om dump vs 本地 ORT layers_ref。

12 层 transformer（out_0..out_11 = layer.0..11 的 /Add_1 输出，(4,257,384)）
+ 最终 projector 输出（out_12 = (1,256,32,32)）。
逐层输出 max|diff| / mean|diff| / 相对误差 / 余弦相似度 -> 误差增长曲线。
"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"


def stats(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    diff = np.abs(a - b)
    denom = np.maximum(np.abs(a), 1e-12)
    rel = np.mean(diff / denom)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return diff.max(), diff.mean(), rel, cos, np.sqrt(np.mean((a - b) ** 2)) / (np.std(a) + 1e-12)


def main():
    board = np.load(D / "layers_out_board.npz")
    ref = np.load(D / "layers_ref.npz")
    names = sorted(board.files, key=lambda s: int(s.split("_")[1]))
    print(f"{'输出':>6} {'形状':>20} {'max|diff|':>12} {'mean|diff|':>12} {'相对误差':>10} {'余弦':>9} {'SNR(dB)':>9}")
    prev_max = 0.0
    for k in names:
        b, r = board[k], ref[k]
        assert b.shape == r.shape, f"{k}: {b.shape} vs {r.shape}"
        mx, mn, rel, cos, nrmse = stats(b, r)
        snr = 20 * np.log10(1.0 / max(nrmse, 1e-12))
        tag = " <-- 突增" if mx > prev_max * 2 and prev_max > 0 else ""
        print(f"{k:>6} {str(b.shape):>20} {mx:12.4e} {mn:12.4e} {rel:10.3%} {cos:9.5f} {snr:9.1f}{tag}")
        prev_max = max(prev_max, mx)


if __name__ == "__main__":
    main()
