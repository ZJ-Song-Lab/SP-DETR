# -*- coding: utf-8 -*-
"""切出 embeddings 内部全部中间张量，一次定位误差产生的具体算子。"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "export_unfold_nano" / "rfdetr-nano.onnx"
OUT = CODE / "runs" / "split_nano"
IN_NPZ = CODE / "runs" / "dump_nano" / "in.npz"

E = "/backbone/backbone.0/encoder/encoder/embeddings"
PROBE = [
    f"{E}/patch_embeddings/Transpose_output_0",   # 展平后的 patch tokens
    f"{E}/Concat_output_0",                        # +cls 拼接
    f"{E}/Add_output_0",                           # +位置编码
    f"{E}/Slice_output_0",                         # 窗口切片 A
    f"{E}/Slice_1_output_0",                       # 窗口切片 B
    f"{E}/Reshape_2_output_0",                     # 窗口 A 重排
    f"{E}/Tile_output_0",                          # 窗口 B 平铺
    f"{E}/Concat_1_output_0",                      # 最终输出
]


def main():
    sub = OUT / "emb_trace.onnx"
    onnx.utils.extract_model(str(SRC), str(sub), ["input"], PROBE)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(sub), so, providers=["CPUExecutionProvider"])
    x = np.load(IN_NPZ)["x"].astype(np.float32)
    outs = sess.run(None, {"input": x})
    np.savez(str(OUT / "emb_trace_ref.npz"),
             **{f"out_{i}": o for i, o in enumerate(outs)})
    for i, (name, o) in enumerate(zip(PROBE, outs)):
        print(f"out_{i} {str(o.shape):>20}  {name.split('/')[-1]}")


if __name__ == "__main__":
    main()
