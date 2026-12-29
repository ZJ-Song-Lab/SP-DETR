#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用最佳 checkpoint 在 valid / test 上评估 COCO mAP（在远程 GPU 服务器上运行）。

加载方式与官方 cookbook 一致: checkpoint_best_total.pth 中的 "model" 键
直接 load_state_dict(strict=True) 到 RFDETRModelModule 的内部模型。

用法:
    python eval_ssdd.py --dataset_dir ... --output_dir ... [--splits val test]
"""
import argparse
import json

import torch

from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

VARIANTS = {
    "nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium,
    "base": RFDETRBase, "large": RFDETRLarge,
}
STRIDE = {"nano": 32, "small": 32, "medium": 32, "base": 56, "large": 32}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=672)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--ckpt", default=None, help="缺省用 output_dir/checkpoint_best_total.pth")
    return ap.parse_args()


def main():
    a = parse_args()
    assert a.resolution % STRIDE[a.variant] == 0, "resolution 必须整除步距"

    ckpt_path = a.ckpt or str(__import__("pathlib").Path(a.output_dir) / "checkpoint_best_total.pth")
    print(f"[eval] 加载权重: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    cls = VARIANTS[a.variant]
    model = cls(num_classes=1, resolution=a.resolution)
    model.model_config.model_name = cls.__name__

    train_config = TrainConfig(
        dataset_file="roboflow",
        dataset_dir=a.dataset_dir,
        output_dir=a.output_dir,
        epochs=1,                  # 仅用于构建 trainer，不影响评估
        batch_size=a.batch_size,
        num_workers=a.num_workers,
        class_names=["ship"],
        tensorboard=False,
        progress_bar="tqdm",
    )

    datamodule = RFDETRDataModule(model.model_config, train_config)
    model_module = RFDETRModelModule(model.model_config, train_config)
    model_module.model.load_state_dict(ckpt["model"], strict=True)
    trainer = build_trainer(train_config, model.model_config)

    results = {}
    if "val" in a.splits:
        print("\n========== valid 集评估 ==========")
        results["val"] = trainer.validate(model_module, datamodule=datamodule)
    if "test" in a.splits:
        print("\n========== test 集评估 ==========")
        results["test"] = trainer.test(model_module, datamodule=datamodule)

    out_file = __import__("pathlib").Path(a.output_dir) / "eval_results.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str),
                        encoding="utf-8")
    print(f"\n[eval] 结果已写入 {out_file}")


if __name__ == "__main__":
    main()
