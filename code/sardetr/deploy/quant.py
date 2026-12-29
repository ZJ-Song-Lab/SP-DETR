# SPDX-License-Identifier: Apache-2.0
"""N4 部署量化辅助：ONNX 导出后的 INT8-PTQ 与四档基准支撑。

四档基准（论文 4.7 表 4）:
    FP16        ATC 直转（atlas/atc_convert.sh，已实现）
    INT8-PTQ    本模块 run_ort_ptq: onnxruntime 静态量化产出 QDQ ONNX → ATC
    INT8-QAT    训练侧（rfdetr TrainConfig 已有 amp/量化钩子则复用，M5 接入）
    全整型      IndexSoftmax/LUT 注意力（借鉴 IntAttention, MLSys 2026），M5 接入

PTQ 走 onnxruntime 而非昇腾量化，原因: 校准在本地/GPU 机上完成，产物为通用 QDQ ONNX，
ATC 对 QDQ 图的支持成熟，避免在 DK 板上跑校准的内存/算力限制。
"""
from __future__ import annotations

from pathlib import Path


def run_ort_ptq(onnx_path: str | Path, calib_images: list[str | Path],
                out_path: str | Path | None = None,
                resolution: int = 672) -> Path:
    """onnxruntime 静态量化（QDQ），calib_images 为校准图路径列表（建议 100~500 张）。

    返回量化后 ONNX 路径（默认 <stem>_int8.onnx）。前置: pip install onnxruntime onnx。
    """
    try:
        from onnxruntime.quantization import QuantType, quantize_static, CalibrationDataReader
    except ImportError as e:
        raise SystemExit("缺少 onnxruntime 量化依赖: pip install onnxruntime onnx") from e

    import numpy as np
    from PIL import Image

    class _Reader(CalibrationDataReader):
        def __init__(self, paths: list[str | Path], size: int):
            self._it = iter(paths)
            self._size = size

        def get_next(self):
            p = next(self._it, None)
            if p is None:
                return None
            img = Image.open(p).convert("RGB").resize((self._size, self._size), Image.BILINEAR)
            x = np.asarray(img, dtype=np.float32) / 255.0
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
            return {"input": x.transpose(2, 0, 1)[None]}  # 与 RF-DETR 导出预处理一致

    onnx_path = Path(onnx_path)
    out_path = Path(out_path) if out_path else onnx_path.with_name(onnx_path.stem + "_int8.onnx")
    quantize_static(str(onnx_path), str(out_path), _Reader(calib_images, resolution),
                    quant_format="QDQ", activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8, per_channel=True)
    print(f"[PTQ] INT8 QDQ ONNX -> {out_path}")
    return out_path
