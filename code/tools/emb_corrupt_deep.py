# -*- coding: utf-8 -*-
"""深挖污染模式：通道周期性 + 污染值是否为污染集合内部置换 + 数值特征。"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "runs" / "split_nano"


def main():
    board = np.load(D / "trace_out_board.npz")["out_0"][0]  # (1024,384)
    ref = np.load(D / "emb_trace_ref.npz")["out_0"][0]
    diff = np.abs(board - ref)
    bad = diff > 0.05

    # 1) 污染通道列表与周期性
    ch_cnt = bad.sum(axis=0)
    chs = np.where(ch_cnt > 0)[0]
    print(f"污染通道数: {len(chs)}/384")
    print(f"通道列表: {chs.tolist()}")
    d = np.diff(chs)
    print(f"通道间隔: {np.unique(d).tolist()}")

    # 2) token 段结构验证
    tok_cnt = bad.sum(axis=1)
    ts = np.where(tok_cnt > 0)[0]
    seg = []
    cur = [ts[0]]
    for t in ts[1:]:
        if t == cur[-1] + 1:
            cur.append(t)
        else:
            seg.append((cur[0], len(cur)))
            cur = [t]
    seg.append((cur[0], len(cur)))
    print(f"\ntoken 段: {seg}")
    starts = [s for s, _ in seg]
    print(f"段起点: {starts}, 步长: {np.unique(np.diff(starts)).tolist()}")

    # 3) 污染元素 ref 值 vs board 值特征
    idx = np.argwhere(bad)
    bv = board[bad]
    rv = ref[bad]
    print(f"\n污染元素 ref|值|: mean={np.abs(rv).mean():.4f} 中位={np.median(np.abs(rv)):.4f} "
          f"max={np.abs(rv).max():.4f}")
    clean = ~bad
    print(f"干净元素 ref|值|: mean={np.abs(ref[clean]).mean():.4f} 中位={np.median(np.abs(ref[clean])):.4f}")
    print(f"污染元素 board|值|: mean={np.abs(bv).mean():.4f} max={np.abs(bv).max():.4f}")
    print(f"board 输出 NaN/Inf: {np.isnan(board).sum()}/{np.isinf(board).sum()}")

    # 4) 置换检验：board 污染值是否匹配污染集合内其他位置的 ref 值
    #    用四元组 (t, c) -> 值 建索引
    print("\n== 置换检验（board 污染值 vs 所有污染位置 ref 值） ==")
    rvals = np.sort(rv)
    hit = 0
    for v in bv[:500]:
        j = np.searchsorted(rvals, v)
        for jj in (j - 1, j):
            if 0 <= jj < len(rvals) and abs(rvals[jj] - v) < 1e-4:
                hit += 1
                break
    print(f"  500 个 board 污染值中命中污染集合 ref 值: {hit}")

    # 5) 每段内通道结构：段内 28 token 的污染通道是否一致
    s0, ln = seg[0]
    sub = bad[s0:s0 + ln]
    per_tok = sub.sum(axis=1)
    print(f"\n段0 (token {s0}..{s0+ln-1}) 每 token 污染通道数: {per_tok.tolist()}")
    ch_set0 = np.where(sub.any(axis=0))[0]
    print(f"段0 涉及通道: {ch_set0.tolist()}")


if __name__ == "__main__":
    main()
