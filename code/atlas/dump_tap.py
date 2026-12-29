# -*- coding: utf-8 -*-
"""板上多 tap dump：加载 tap OM 推理一张图，全部输出存 npz。
用法: python3 dump_tap.py <tap.om> <img>"""
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "/root/atlas_exp/scripts")
from acl_infer import RFDETR_ACL, preprocess

om, img_path = sys.argv[1], sys.argv[2]
m = RFDETR_ACL(om, device_id=0)
try:
    with Image.open(img_path) as im:
        im.load()
        x = preprocess(im, 512, 512)
    outs = m.infer(x)
    d = {}
    for i, o in enumerate(outs):
        arr = np.asarray(o).reshape(-1)  # 展平便于存储（shape 会在本地对照恢复）
        d[f"out_{i}"] = o
        print(f"out_{i} shape {list(o.shape)} range [{o.min():.4f}, {o.max():.4f}] MAE_self=0")
    np.savez("/root/atlas_exp/tap_out.npz", **d)
    np.save("/root/atlas_exp/tap_input.npy", x)
    print("saved tap_out.npz tap_input.npy")
finally:
    m.destroy()
