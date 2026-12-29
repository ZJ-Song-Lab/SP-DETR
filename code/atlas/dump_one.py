#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单输入张量 OM 推理 dump：对比 NPU 输出与本地 ORT 输出，定位 mAP 掉点根因。

板上用法:
    python3 scripts/dump_one.py --om models/xxx.om --npz in.npz --out out.npz

npz 输入: x (1,3,H,W) float32 —— 本地 preprocess 生成，保证输入逐位一致
npz 输出: dets (Q,4) / labels (Q,C) —— OM 原始输出，不做任何后处理
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acl_infer import RFDETR_ACL, split_outputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--om", required=True)
    ap.add_argument("--npz", required=True, help="本地生成的输入 npz（含 x）")
    ap.add_argument("--out", required=True, help="输出 npz 路径")
    a = ap.parse_args()

    d = np.load(a.npz)
    x = d["x"]
    model = RFDETR_ACL(a.om)
    try:
        outs = model.infer(x)
        dets, labels = split_outputs(outs, model.out_dims)
        np.savez(a.out, dets=dets, labels=labels,
                 out_dims=np.array(model.out_dims))
        print(f"[dump] dets {dets.shape} labels {labels.shape} -> {a.out}")
        print(f"[dump] dets range  [{dets.min():.6f}, {dets.max():.6f}]")
        print(f"[dump] labels range [{labels.min():.6f}, {labels.max():.6f}]")
    finally:
        model.destroy()


if __name__ == "__main__":
    main()
