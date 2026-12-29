# -*- coding: utf-8 -*-
"""切出 PatchEmbed Conv 输出 + embeddings 最终输出，验证误差是否来自 Conv 算子。"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

CODE = Path(__file__).resolve().parent.parent
SRC = CODE / "runs" / "export_unfold_nano" / "rfdetr-nano.onnx"
OUT = CODE / "runs" / "split_nano"
IN_NPZ = CODE / "runs" / "dump_nano" / "in.npz"


def main():
    m = onnx.load(str(SRC))
    nodes = list(m.graph.node)
    conv_out = next(n.output[0] for n in nodes
                    if n.name.endswith("patch_embeddings/projection/Conv"))
    final = "/backbone/backbone.0/encoder/encoder/embeddings/Concat_1_output_0"
    sub = OUT / "conv_emb.onnx"
    onnx.utils.extract_model(str(SRC), str(sub), ["input"], [conv_out, final])

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(sub), so, providers=["CPUExecutionProvider"])
    x = np.load(IN_NPZ)["x"].astype(np.float32)
    outs = sess.run(None, {"input": x})
    np.savez(str(OUT / "conv_emb_ref.npz"), out_0=outs[0], out_1=outs[1])
    print(f"conv 输出: {outs[0].shape} 范围 [{outs[0].min():.4f}, {outs[0].max():.4f}]")
    print(f"emb  最终: {outs[1].shape}")
    print(f"[done] {sub.name} + conv_emb_ref.npz")


if __name__ == "__main__":
    main()
