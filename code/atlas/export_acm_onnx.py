# -*- coding: utf-8 -*-
"""导出 ACM checkpoint 为板上部署 ONNX（与 M1 base 同规格）。

ACM 训练侧不改变模型结构——部署图与基线完全相同，pv_head.* 仅为训练/PV 推理
抑制用的附加线性头。板上部署导出标准 rfdetr-nano 图（不含 PV），
对应论文 nosup 口径（conf=0.3 下与 sup 一致，见 4.4/4.5 节）。

契约（与 remote/export_onnx.py 一致）:
    输入  "input"  : 1x3x512x512 fp32, RGB, [0,1] 后 ImageNet 归一化
    输出  "dets"   : 1x300x4 归一化 cxcywh
          "labels" : 1x300x1 原始 logits
    opset 17，静态 shape。

用法:
    python export_acm_onnx.py [--ckpt path] [--export_dir runs/atlas_acm/onnx]
"""
import argparse
from pathlib import Path

import torch

from rfdetr import RFDETRNano

ROOT = Path(__file__).resolve().parents[1]  # code/


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "remote_artifacts/output_acm_nano_s13/checkpoint_best_total.pth"))
    ap.add_argument("--export_dir", default=str(ROOT / "runs/atlas_acm/onnx"))
    ap.add_argument("--resolution", type=int, default=512)
    a = ap.parse_args()

    ckpt_path = Path(a.ckpt)
    print(f"[export] 加载权重: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = dict(ckpt["model"])
    pv_keys = sorted(k for k in sd if k.startswith("pv_head."))
    for k in pv_keys:
        del sd[k]
    print(f"[export] 剥离 pv_head 键 {len(pv_keys)} 个: {pv_keys}")

    model = RFDETRNano(num_classes=1, resolution=a.resolution)
    model.model.model.load_state_dict(sd, strict=True)
    print(f"[export] 权重已加载（strict），参数量 {sum(p.numel() for p in model.model.model.parameters())/1e6:.1f}M")

    export_dir = Path(a.export_dir)
    onnx_path = model.export(
        output_dir=str(export_dir),
        format="onnx",
        opset_version=17,
        shape=(a.resolution, a.resolution),
        batch_size=1,
        verbose=False,  # verbose=True 会逐节点打印，Windows 管道下拖垮导出
    )
    print(f"[export] ONNX 已导出: {onnx_path}")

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


if __name__ == "__main__":
    main()
