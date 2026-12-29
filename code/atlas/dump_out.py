# -*- coding: utf-8 -*-
"""板上单图 dump 原始输出（dets/labels），用于与本地 onnxruntime 输出做数值对齐。
用法: python3 dump_out.py <model.om> <img>"""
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
    dets = outs[0] if outs[0].shape[-1] == 4 else outs[1]
    labels = outs[1] if outs[0].shape[-1] == 4 else outs[0]
    dets, labels = dets[0], labels[0]
    print("dets", dets.shape, "min", float(dets.min()), "max", float(dets.max()),
          "mean_abs", float(np.abs(dets).mean()))
    print("labels", labels.shape, "min", float(labels.min()), "max", float(labels.max()))
    sig = 1.0 / (1.0 + np.exp(-np.clip(labels.astype(np.float64), -88, 88)))
    print("sigmoid col0 max", float(sig[:, 0].max()), "col1 max", float(sig[:, 1].max()))
    np.save("/root/atlas_exp/dump_dets.npy", dets)
    np.save("/root/atlas_exp/dump_labels.npy", labels)
    np.save("/root/atlas_exp/dump_input.npy", x)
    print("saved dump_dets.npy dump_labels.npy dump_input.npy")
finally:
    m.destroy()
