# -*- coding: utf-8 -*-
"""本地 onnxruntime 同图同输入对比板上 OM dump 的原始输出，量化 ATC fp16 数值偏差。
用法: python cmp_dump_ref.py --onnx <m.onnx> --img <img> --dump-dir <dump目录>"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acl_infer import preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--dump-dir", required=True)
    a = ap.parse_args()

    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    with Image.open(a.img) as im:
        im.load()
        x = preprocess(im, 512, 512)
    outs = sess.run(None, {inp.name: x})
    dets = outs[0] if outs[0].shape[-1] == 4 else outs[1]
    labels = outs[1] if outs[0].shape[-1] == 4 else outs[0]
    dets, labels = dets[0], labels[0]
    rd = np.load(Path(a.dump_dir) / "dump_dets.npy")
    rl = np.load(Path(a.dump_dir) / "dump_labels.npy")

    print(f"dets  ref[{dets.shape}] board[{rd.shape}]")
    print(f"labels ref[{labels.shape}] board[{rl.shape}]")

    dd = np.abs(dets - rd)
    dl = np.abs(labels - rl)

    inp_path = Path(a.dump_dir) / "dump_input.npy"
    if inp_path.exists():
        xi = np.load(inp_path)
        di = np.abs(x - xi)
        print(f"\ninput MAE={di.mean():.6f} max={di.max():.6f}")
    else:
        print("\n(无 dump_input.npy，跳过输入对比)")

    print(f"\ndets  MAE={dd.mean():.5f} max={dd.max():.5f}  (>0.01 的元素比例 {(dd>0.01).mean():.3%})")
    print(f"labels MAE={dl.mean():.5f} max={dl.max():.5f}  (>0.1 的元素比例 {(dl>0.1).mean():.3%})")

    # 逐 query 对比 top-10（按参考 sigmoid 分数）
    sig = 1.0 / (1.0 + np.exp(-np.clip(labels.astype(np.float64), -88, 88)))
    sig_b = 1.0 / (1.0 + np.exp(-np.clip(rl.astype(np.float64), -88, 88)))
    top = np.argsort(-sig[:, 0])[:10]
    print("\nquery  ref_score  board_score  d_score | ref_box(cxcywh) -> board_box")
    for q in top:
        rb, bb = dets[q], rd[q]
        print(f"{q:5d}  {sig[q,0]:.4f}     {sig_b[q,0]:.4f}      {sig_b[q,0]-sig[q,0]:+.4f} | "
              f"({rb[0]:.3f},{rb[1]:.3f},{rb[2]:.3f},{rb[3]:.3f}) -> "
              f"({bb[0]:.3f},{bb[1]:.3f},{bb[2]:.3f},{bb[3]:.3f})")
    # 排序一致性：board 分数前10 的 query 集合 vs ref 前10
    top_b = set(np.argsort(-sig_b[:, 0])[:10].tolist())
    print(f"\ntop-10 query 重合: {len(top_b & set(top.tolist()))}/10")


if __name__ == "__main__":
    main()
