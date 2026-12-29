# -*- coding: utf-8 -*-
"""embeddings + layer.0 输出对比：定位误差进入点。"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"


def stats(name, a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    diff = np.abs(a - b)
    rmse = np.sqrt(np.mean((a - b) ** 2))
    snr = 20 * np.log10(np.std(a) / max(rmse, 1e-12))
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    print(f"{name:>10}  max={diff.max():.4e}  mean={diff.mean():.4e}  "
          f"cos={cos:.6f}  SNR={snr:.1f}dB  ref_std={np.std(a):.4f}")


def main():
    board = np.load(D / "emb_out_board.npz")
    ref = np.load(D / "emb_layer0_ref.npz")
    stats("emb", ref["out_0"], board["out_0"])
    stats("layer0", ref["out_1"], board["out_1"])


if __name__ == "__main__":
    main()
