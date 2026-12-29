#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SSDD SAR 舰船检测 —— RF-DETR 高精度微调（在远程 GPU 服务器上运行）。

复现配置（准确率优先，依据 RF-DETR 官方 cookbook 微调建议）:
    - RFDETRBase: DINOv2-S windowed backbone + LW-DETR 解码器（stride 56）
    - resolution=672（56 的倍数；多尺度 expanded 后 392~952）
    - 有效批 16 = batch_size 4 x grad_accum_steps 4
    - lr = lr_encoder = 1e-4（官方微调推荐，backbone 过拟合时 lr_encoder 减半）
    - EMA + 多尺度(per_batch) + expanded_scales + early stopping(25)
    - epochs=100, seed=7

用法（由 run_train.py 调用，也可手动）:
    python train_ssdd.py --dataset_dir /root/autodl-tmp/data/ssdd_roboflow \
        --output_dir /root/autodl-tmp/rfdetr_ssdd/output
"""
import argparse
from pathlib import Path

from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.utilities.reproducibility import seed_all

VARIANTS = {
    "nano": RFDETRNano,
    "small": RFDETRSmall,
    "medium": RFDETRMedium,
    "base": RFDETRBase,
    "large": RFDETRLarge,
}
# resolution 必须整除 patch_size * num_windows
STRIDE = {"nano": 32, "small": 32, "medium": 32, "base": 56, "large": 32}
PRETRAIN = {"base": "rf-detr-base.pth", "large": "rf-detr-large-2026.pth",
            "small": "rf-detr-small.pth", "medium": "rf-detr-medium.pth",
            "nano": "rf-detr-nano.pth"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True, help="Roboflow 布局数据根目录(含 train/valid/test)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=672)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum_steps", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_encoder", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--early_stopping_patience", type=int, default=25)
    ap.add_argument("--no_multi_scale", action="store_true",
                    help="关闭多尺度（省约 40%% 时间，mAP 平台期后再开）")
    ap.add_argument("--no_early_stopping", action="store_true")
    ap.add_argument("--resume", default=None, help="显式指定 ckpt；缺省时自动找 last.ckpt")
    return ap.parse_args()


def main():
    a = parse_args()

    stride = STRIDE[a.variant]
    if a.resolution % stride != 0:
        raise SystemExit(
            f"resolution={a.resolution} 必须被 {a.variant} 的 patch*windows={stride} 整除。"
            f"建议值: {', '.join(str(stride * k) for k in (6, 8, 10, 12, 14))}")

    print("=" * 60)
    print(f"RF-DETR {a.variant} | SSDD 单类舰船检测 | resolution={a.resolution}")
    print(f"有效批 = {a.batch_size} x {a.grad_accum_steps} = {a.batch_size * a.grad_accum_steps}")
    print(f"多尺度: {'OFF' if a.no_multi_scale else 'per_batch + expanded'}")
    print("=" * 60)

    seed_all(a.seed)
    cls = VARIANTS[a.variant]
    model = cls(num_classes=1, resolution=a.resolution)
    model.model_config.model_name = cls.__name__

    extra = {}
    if a.no_multi_scale:
        extra["multi_scale"] = False  # TrainConfig 接受 bool，False -> OFF

    train_config = TrainConfig(
        dataset_file="roboflow",
        dataset_dir=a.dataset_dir,
        output_dir=a.output_dir,
        epochs=a.epochs,
        batch_size=a.batch_size,
        grad_accum_steps=a.grad_accum_steps,
        num_workers=a.num_workers,
        lr=a.lr,
        lr_encoder=a.lr_encoder,
        use_ema=True,
        expanded_scales=True,
        early_stopping=not a.no_early_stopping,
        early_stopping_patience=a.early_stopping_patience,
        seed=a.seed,
        tensorboard=True,
        class_names=["ship"],
        compute_train_metrics=True,
        compute_val_loss=True,
        run_test=False,
        progress_bar="tqdm",
        notes={"project": "SSDD SAR ship reproduction", "variant": a.variant,
               "resolution": a.resolution},
        **extra,
    )

    datamodule = RFDETRDataModule(model.model_config, train_config)
    model_module = RFDETRModelModule(model.model_config, train_config)
    trainer = build_trainer(train_config, model.model_config)

    resume = a.resume
    if resume is None:
        # RF-DETR build_trainer 的续训点是 Lightning ModelCheckpoint(filename="last")
        # -> last.ckpt（此前误写 checkpoint_last.pth，该文件从不存在，中断续训会静默失败）
        last = Path(a.output_dir) / "last.ckpt"
        if last.exists():
            resume = str(last)
            print(f"[resume] 检测到 {resume}，自动续训")

    trainer.fit(model_module, datamodule=datamodule, ckpt_path=resume)

    print("\n" + "=" * 60)
    print("训练完成。关键产物:")
    print(f"  最佳权重: {Path(a.output_dir) / 'checkpoint_best_total.pth'}")
    print(f"  最新权重: {Path(a.output_dir) / 'last.ckpt'}")
    print(f"  指标CSV: {Path(a.output_dir) / 'metrics.csv'}")
    print(f"  评估:    python run_train.py eval")
    print("=" * 60)


if __name__ == "__main__":
    main()
