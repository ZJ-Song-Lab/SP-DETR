# -*- coding: utf-8 -*-
"""分析 out_0 (1,1024,384) 被污染元素的几何/数值模式。

检验：
1. 污染 token 的空间分布（32x32 网格，token=h*32+w）
2. 污染值是否是邻居拷贝（相邻 token / 相邻通道 / 2D tile 内偏移）
3. 污染通道的分布
"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"


def main():
    board = np.load(D / "trace_out_board.npz")["out_0"][0]  # (1024,384)
    ref = np.load(D / "emb_trace_ref.npz")["out_0"][0]
    diff = np.abs(board - ref)
    bad = diff > 0.05  # 污染元素
    print(f"污染元素: {bad.sum()}/{bad.size} = {bad.mean():.3%}")
    bad_tok = np.where(bad.any(axis=1))[0]
    print(f"污染 token 数: {len(bad_tok)}/1024")

    # 1) 空间分布：token -> (h,w)
    h, w = bad_tok // 32, bad_tok % 32
    print(f"\n污染 token 的 h 分布: min={h.min()} max={h.max()} 唯一值数={len(np.unique(h))}")
    print(f"污染 token 的 w 分布: min={w.min()} max={w.max()} 唯一值数={len(np.unique(w))}")
    grid = np.zeros((32, 32), int)
    np.add.at(grid, (h, w), 1)
    print(f"\n32x32 每格污染通道数（行 h，列 w，只显示非零行）:")
    for hh in range(32):
        if grid[hh].any():
            print(f"  h={hh:2d}: " + " ".join(f"{x:2d}" if x else " ." for x in grid[hh]))

    # 2) 邻居拷贝检验：board[t,c] 是否等于 ref[t',c']（附近偏移）
    print("\n== 污染元素的来源检验（前 200 个污染元素） ==")
    idx = np.argwhere(bad)[:200]
    hits = {"self+delta": 0, "tok+1": 0, "tok-1": 0, "ch+1": 0, "ch-1": 0, "none": 0}
    examples = []
    for t, c in idx:
        v = board[t, c]
        cand = {"self+delta": None, "tok+1": ref[t + 1, c] if t + 1 < 1024 else None,
                "tok-1": ref[t - 1, c] if t > 0 else None,
                "ch+1": ref[t, c + 1] if c + 1 < 384 else None,
                "ch-1": ref[t, c - 1] if c > 0 else None}
        matched = False
        for k, u in cand.items():
            if u is not None and abs(v - u) < 1e-3:
                hits[k] += 1
                matched = True
                if len(examples) < 8:
                    examples.append((t, c, v, ref[t, c], k))
                break
        if not matched:
            hits["none"] += 1
    print(f"  匹配统计: {hits}")
    for t, c, v, r, k in examples:
        print(f"    token={t} ch={c}: board={v:.6f} ref={r:.6f} 匹配={k}")

    # 3) 污染 token 内通道分布
    ch_cnt = bad.sum(axis=0)
    print(f"\n每通道污染 token 数: max={ch_cnt.max()} (ch={ch_cnt.argmax()}), "
          f"非零通道数={np.sum(ch_cnt>0)}/384")


if __name__ == "__main__":
    main()
