# -*- coding: utf-8 -*-
"""导出无 GridSample 算子的微调 RF-DETR ONNX（Gather 版 deformable sampler）。

背景（板上 mAP 掉点根因验证）:
    Atlas 200I DK 的 ATC 把 GridSampler2D 下沉到 AI_CPU 自研实现，与
    PyTorch/ORT 的 bilinear 采样存在数值偏差 —— 单图 dump 对比 dets
    max|diff|≈1.0，比 fp32 舍入误差高 4 个数量级，是板上 mAP 掉 12~16
    点的头号嫌疑根因；fp32 重转（must_keep_origin_dtype）证明与精度
    模式无关。

方案:
    用官方 LiteRT 导出预留的 sampler 替换钩子
    rfdetr.export._litert.sampling.pixel_row_grid_sample —— 数学上等价
    F.grid_sample(bilinear, zeros, align_corners=False)，但以 F.embedding
    （ONNX Gather）+ 四角加权实现。替换全部 MSDeformAttn 实例后导出，
    GridSample=0 的图若在板上恢复对齐即实锤根因，同时直接构成部署解法。

用法（本地 CPU 即可）:
    python tools/export_unfold_onnx.py \
        --output_dir remote_artifacts/output_nano_s7 --variant nano --resolution 512 \
        --export_dir runs/export_unfold_nano \
        --ref remote_artifacts/output_nano_s7/onnx/rfdetr-nano.onnx \
        --npz runs/dump_nano/in.npz
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.export._litert.sampling import pixel_row_grid_sample
from rfdetr.models.ops.modules.ms_deform_attn import MSDeformAttn

VARIANTS = {
    "nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium,
    "base": RFDETRBase, "large": RFDETRLarge,
}
STRIDE = {"nano": 32, "small": 32, "medium": 32, "base": 56, "large": 32}


def compare(new_onnx: str, ref_onnx: str, npz_path: str) -> None:
    """同输入下新 ONNX 与原 ONNX 的 ORT 输出逐位对比。"""
    import onnxruntime as ort

    x = np.load(npz_path)["x"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s_new = ort.InferenceSession(new_onnx, so, providers=["CPUExecutionProvider"])
    s_ref = ort.InferenceSession(ref_onnx, so, providers=["CPUExecutionProvider"])
    name = s_new.get_inputs()[0].name
    outs_new = s_new.run(None, {name: x})
    outs_ref = s_ref.run(None, {name: x})
    for i, (n_, r_) in enumerate(zip(outs_new, outs_ref)):
        diff = np.abs(n_.astype(np.float64) - r_.astype(np.float64))
        print(f"[cmp] out[{i}] {n_.shape}: max|diff|={diff.max():.3e} mean={diff.mean():.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True, help="训练输出目录（取 checkpoint）")
    ap.add_argument("--export_dir", required=True)
    ap.add_argument("--variant", default="nano", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--ckpt", default=None, help="缺省 output_dir/checkpoint_best_total.pth")
    ap.add_argument("--ref", default=None, help="原 ONNX，导出后同输入对比")
    ap.add_argument("--npz", default=None, help="对比用输入 npz（含 x）")
    a = ap.parse_args()
    assert a.resolution % STRIDE[a.variant] == 0, "resolution 必须整除步距"

    ckpt_path = Path(a.ckpt) if a.ckpt else Path(a.output_dir) / "checkpoint_best_total.pth"
    print(f"[unfold] 加载权重: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = VARIANTS[a.variant](num_classes=1, resolution=a.resolution)
    model.model.model.load_state_dict(ckpt["model"], strict=True)
    print("[unfold] 权重加载完成")

    # 替换 deformable attention 的 sampler。实例属性替换；RFDETR.export()
    # 内部 deepcopy 模型副本，替换随之进入导出图。
    attentions = [m for m in model.model.model.modules() if isinstance(m, MSDeformAttn)]
    for m in attentions:
        m.grid_sample = pixel_row_grid_sample
    print(f"[unfold] 已替换 {len(attentions)} 个 MSDeformAttn.grid_sample")

    onnx_path = model.export(
        output_dir=str(a.export_dir),
        format="onnx",
        opset_version=17,
        shape=(a.resolution, a.resolution),
        batch_size=1,
    )
    print(f"\n[unfold] ONNX 已导出: {onnx_path}")

    # 算子普查：确认图中已无 GridSample
    import onnx
    m = onnx.load(str(onnx_path))
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    grid_samples = ops.get("GridSample", 0)
    print(f"[unfold] GridSample={grid_samples} (期望 0)  Gather={ops.get('Gather', 0)}  "
          f"Embedding={ops.get('Embedding', 0)}  总节点={len(m.graph.node)}")
    assert grid_samples == 0, "导出图中仍有 GridSample 算子！"

    if a.ref and a.npz:
        print(f"[unfold] 与原 ONNX 对比: ref={a.ref} npz={a.npz}")
        compare(str(onnx_path), a.ref, a.npz)


if __name__ == "__main__":
    main()
