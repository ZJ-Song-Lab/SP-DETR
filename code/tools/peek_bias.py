# -*- coding: utf-8 -*-
"""快查: fp32 图与 int8(fixed4) 图中 stages.0.0 八条链的 Conv/Add 结构."""
import json
from pathlib import Path

import onnx

RUNS = Path(__file__).resolve().parent.parent / "runs" / "onnx"
SRC = RUNS / "rfdetr-nano-s13-gt-int8ms-fixed4.onnx"
FP32 = RUNS / "rfdetr-nano-s13-gathertok.onnx"

metas = json.loads((RUNS / "tap_meta_all_fixed4.json").read_text())["taps"]

for label, path in (("int8-fixed4", SRC), ("fp32", FP32)):
    m = onnx.load(str(path))
    g = m.graph
    prod = {}
    for n in g.node:
        for o in n.output:
            if o:
                prod[o] = n
    print(f"\n===== {label} =====")
    for r in range(72, 80):
        tap = metas[r]["tap"]
        # tap 名在 fp32 图可能无对应 (int8 图 Dequant 输出名 == fp32 图某节点输出名)
        if tap not in prod:
            print(f"row {r}: tap 不存在于 {label} 图")
            continue
        node = prod[tap]
        # 向上打印链
        chain = []
        cur = node
        for _ in range(3):
            chain.append(f"{cur.op_type}({len(cur.input)}in)")
            if not cur.input:
                break
            nxt = prod.get(cur.input[0])
            if nxt is None:
                break
            cur = nxt
        print(f"row {r}: {' <- '.join(chain)}  {tap.split('stages.0/')[-1][:50]}")
