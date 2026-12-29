# -*- coding: utf-8 -*-
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
t = np.load(RUNS / "tap_fp32_000011.npz")
m = json.loads((RUNS / "tap_meta.json").read_text())
print(f"arrays: {len(t.files)}")
for i, x in enumerate(m["taps"]):
    v = t[x["tap"]]
    print(f'{i:3d} {x["tap"][:55]:55s} {str(v.shape):22s} '
          f'range=[{v.min():9.3f},{v.max():9.3f}]')
