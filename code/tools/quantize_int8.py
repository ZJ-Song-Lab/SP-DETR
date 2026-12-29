# -*- coding: utf-8 -*-
"""s13 gathertok ONNX 静态 INT8 量化（表 4 INT8-PTQ 档，03-实验方案.md §7）。

保守配置（transformer 模型对量化敏感，防掉点过大）：
    - QDQ 格式（ATC 对 QDQ 支持最好）
    - 仅量化 Conv / MatMul（跳过 LayerNorm/Softmax/Add/Mul/Erf 等敏感算子）
    - 权重 per-channel QInt8，激活 per-tensor QUInt8
    - MinMax 校准（比 Entropy 稳定，对检测保守）
    - 校准集 = SSDD train 等距抽 N 张，预处理与 acl_infer.preprocess 完全一致
    - optimize_model=False（不动图结构，等价性已验证过的 gathertok 图保持原样）

用法:
    python tools/quantize_int8.py --src runs/split_nano/rfdetr-nano-s13-gathertok.onnx \
        --out runs/onnx/rfdetr-nano-s13-gt-int8.onnx --n-calib 100
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "atlas"))
from acl_infer import preprocess  # 板外 import：与推理完全同口径（bilinear half-pixel + ImageNet）

TRAIN_DIR = CODE / "dataset_ssdd" / "train"

# ort 1.19.2 bug 绕行：QDQQuantizer.adjust_tensor_ranges 对 Softmax 输出无条件写 [0,1]
# range，而该 tensor 若未被校准收集（Softmax 不是量化算子的直接输入），TensorsData 会
# 拒绝新增 key。放开 __setitem__ 的新增限制（只影响这一处兜底写入）。
import onnxruntime.quantization.calibrate as _cal

def _setitem_allow_new(self, key, value):
    self.data[key] = value

_cal.TensorsData.__setitem__ = _setitem_allow_new


class SSDDCalibReader(CalibrationDataReader):
    """SSDD train 等距抽样，preprocess 与板上推理逐位一致。"""

    def __init__(self, input_name: str, n: int, height: int, width: int):
        jpgs = sorted(TRAIN_DIR.glob("*.jpg"))
        assert jpgs, f"无校准图: {TRAIN_DIR}"
        idx = np.unique(np.linspace(0, len(jpgs) - 1, n).round().astype(int))
        self.imgs = [jpgs[i] for i in idx]
        self.input_name = input_name
        self.h, self.w = height, width
        self._i = 0
        print(f"[calib] train {len(jpgs)} 张等距抽 {len(self.imgs)} 张校准")

    def get_next(self):
        if self._i >= len(self.imgs):
            return None
        from PIL import Image
        p = self.imgs[self._i]
        self._i += 1
        with Image.open(p) as im:
            im.load()
            x = preprocess(im, self.h, self.w)
        return {self.input_name: x}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-calib", type=int, default=100)
    ap.add_argument("--per-channel", type=int, default=1)
    ap.add_argument("--ops", default="Conv,MatMul",
                    help="量化算子集（逗号分隔；保守起见不含 LayerNorm/Softmax）")
    ap.add_argument("--exclude", default="",
                    help="排除的节点名（逗号分隔；默认空。检测头示例: /bbox_embed/layers.0/MatMul,...")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    _, _, H, W = [int(d) for d in inp.shape]
    print(f"[src] {src.name} input={inp.shape} {src.stat().st_size/1e6:.1f}MB")

    reader = SSDDCalibReader(inp.name, a.n_calib, H, W)
    excl = [s.strip() for s in a.exclude.split(",") if s.strip()]
    if excl:
        print(f"[exclude] {len(excl)} 个节点保持 fp: {excl}")
    quantize_static(
        str(src), str(out), reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=bool(a.per_channel),
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=[s.strip() for s in a.ops.split(",") if s.strip()],
        nodes_to_exclude=excl or None,
    )
    print(f"[done] {out} {out.stat().st_size/1e6:.1f}MB（fp32 源 {src.stat().st_size/1e6:.1f}MB）")


if __name__ == "__main__":
    main()
