#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从最佳 checkpoint 导出 ONNX（在远程 GPU 服务器上运行）。

导出契约（Atlas 端 acl_infer.py 依赖）:
    输入  "input"  : 1x3xHxW fp32, RGB, [0,1] 后 ImageNet 归一化
                     mean=[0.485,0.456,0.406] std=[0.229,0.224,0.225]
    输出  "dets"   : 1xQx4 归一化 cxcywh (Q=300)
          "labels" : 1xQxC 原始 logits（逐类 sigmoid，单类 C=1，无背景列）
    opset 17，静态 shape。

用法:
    python export_onnx.py --output_dir ... [--export_dir output_dir/onnx]
"""
import argparse
from pathlib import Path

import torch

from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall

VARIANTS = {
    "nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium,
    "base": RFDETRBase, "large": RFDETRLarge,
}
STRIDE = {"nano": 32, "small": 32, "medium": 32, "base": 56, "large": 32}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True, help="训练输出目录")
    ap.add_argument("--export_dir", default=None, help="缺省 output_dir/onnx")
    ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=672)
    ap.add_argument("--ckpt", default=None, help="缺省用 output_dir/checkpoint_best_total.pth")
    return ap.parse_args()


def main():
    a = parse_args()
    assert a.resolution % STRIDE[a.variant] == 0, "resolution 必须整除步距"
    export_dir = Path(a.export_dir) if a.export_dir else Path(a.output_dir) / "onnx"

    ckpt_path = Path(a.ckpt) if a.ckpt else Path(a.output_dir) / "checkpoint_best_total.pth"
    print(f"[export] 加载权重: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    cls = VARIANTS[a.variant]
    model = cls(num_classes=1, resolution=a.resolution)
    # RFDETR 包装类：model.model 是 ModelContext，model.model.model 才是 LWDETR(nn.Module)
    model.model.model.load_state_dict(ckpt["model"], strict=True)
    print(f"[export] 权重已加载，参数量 {sum(p.numel() for p in model.model.model.parameters())/1e6:.1f}M")

    onnx_path = model.export(
        output_dir=str(export_dir),
        format="onnx",
        opset_version=17,
        shape=(a.resolution, a.resolution),
        batch_size=1,
    )
    print(f"\n[export] ONNX 已导出: {onnx_path}")

    # 打印输入输出契约，供 ATC / ACL 端核对
    try:
        import onnx
        m = onnx.load(str(onnx_path))
        onnx.checker.check_model(m)
        for i in m.graph.input:
            dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
            print(f"  input  {i.name}: {dims}")
        for o in m.graph.output:
            dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
            print(f"  output {o.name}: {dims}")
        print("  onnx checker: ok")
    except ImportError:
        print("  (未装 onnx 包，跳过契约检查: pip install onnx)")

    print(f"\n下一步: 下载 {onnx_path} 后传到 Atlas 200I DK 执行 atlas/atc_convert.sh")


if __name__ == "__main__":
    main()
