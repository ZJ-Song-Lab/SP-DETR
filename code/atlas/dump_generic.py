#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""泛化 OM dump：任意单输入 npz 键，全部输出按序保存 out_0, out_1, ...

板上用法:
    python3 scripts/dump_generic.py --om models/xxx.om --npz in.npz --key x --out out.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acl_infer import RFDETR_ACL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--om", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--key", default="x", help="npz 里的输入数组键名")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = np.load(a.npz)
    x = np.ascontiguousarray(d[a.key], dtype=np.float32)
    print(f"[dump] 输入 {a.key} {x.shape} {x.dtype}")
    model = RFDETR_ACL(a.om)
    try:
        outs = model.infer(x)
        np.savez(a.out, **{f"out_{i}": o for i, o in enumerate(outs)})
        for i, o in enumerate(outs):
            print(f"[dump] out_{i} {o.shape} range [{o.min():.6f}, {o.max():.6f}]")
        print(f"[dump] -> {a.out}")
    finally:
        model.destroy()


if __name__ == "__main__":
    main()
