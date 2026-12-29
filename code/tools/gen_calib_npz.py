# -*- coding: utf-8 -*-
"""生成 modelslim 板上 PTQ 用的校准数据 npz（与推理 preprocess 完全同口径）。"""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "atlas"))
from acl_infer import preprocess

TRAIN_DIR = CODE / "dataset_ssdd" / "train"
N, H, W = 100, 512, 512

jpgs = sorted(TRAIN_DIR.glob("*.jpg"))
idx = np.unique(np.linspace(0, len(jpgs) - 1, N).round().astype(int))
from PIL import Image
xs = []
for i in idx:
    with Image.open(jpgs[i]) as im:
        im.load()
        xs.append(preprocess(im, H, W))
x = np.stack(xs).astype(np.float32)  # (N,1,3,512,512)
out = CODE / "runs" / "calib_s13.npz"
out.parent.mkdir(exist_ok=True)
np.savez(out, x=x)
print(f"[done] {out} {x.shape} {out.stat().st_size/1e6:.0f}MB")
