# -*- coding: utf-8 -*-
"""本地 ORT 跑 tap ONNX 生成参考输出，并与板上 tap_out.npz 逐 tap 对比。
第一个 MAE 爆炸的 tap 即为发散层。

用法:
    python cmp_tap.py --tap onnx --ref ref.npz            # 只生成参考
    python cmp_tap.py --tap onnx --ref ref.npz --board board.npz  # 生成参考并对比

板上 npz 键为 out_0..out_N（图输出顺序），本地参考按保存键序一一对应。"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acl_infer import preprocess

IMG = r"code\dataset_ssdd\test\000011.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", required=True, help="tap ONNX 路径")
    ap.add_argument("--ref", required=True, help="参考 npz 输出路径")
    ap.add_argument("--board-npz", default=None, help="板上 dump 的 npz")
    ap.add_argument("--skip-ref", action="store_true", help="参考已存在时跳过重新生成")
    a = ap.parse_args()

    sess = ort.InferenceSession(a.tap, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out_names = [o.name for o in sess.get_outputs()]  # 前两个是 dets/labels，其余为 tap

    if not (a.skip_ref and Path(a.ref).exists()):
        with Image.open(IMG) as im:
            im.load()
            x = preprocess(im, 512, 512)
        outs = sess.run(None, {inp.name: x})
        ref = {f"out_{i}": o for i, o in enumerate(outs)}
        np.savez(a.ref, **ref)
        print(f"[done] 参考输出 -> {a.ref}")
    else:
        ref = dict(np.load(a.ref))
        print(f"[skip] 参考已存在 -> {a.ref}")

    for k, v in ref.items():
        print(f"[ref] out_{k.split('_')[1]}: shape {list(v.shape)} range [{v.min():.4f}, {v.max():.4f}]")

    if a.board_npz:
        board = np.load(a.board_npz)
        print("\n===== 板上 OM vs 本地 ORT 逐 tap 对比 =====")
        for i in range(len(ref)):
            b = board[f"out_{i}"]
            r = ref[f"out_{i}"]
            if b.shape != r.shape:
                print(f"out_{i}: 形状不一致 板{list(b.shape)} vs 参{list(r.shape)}")
                continue
            dd = np.abs(b.astype(np.float64) - r.astype(np.float64))
            rel = dd.max() / (np.abs(r).max() + 1e-12)
            print(f"out_{i}: MAE={dd.mean():.6g} max={dd.max():.6g} rel_max={rel:.3%} "
                  f"(>1e-3 比例 {(dd > 1e-3).mean():.2%})")


if __name__ == "__main__":
    main()
