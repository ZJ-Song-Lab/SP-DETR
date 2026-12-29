#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SSDD SAR 舰船检测 —— ACM 伪影感知匹配训练（M1 配方 + --acm 开关，远程 GPU 服务器运行）。

复刻 train_ssdd.py 的 M1 配方（与 remote/queue_m1.sh 训练参数完全一致，
仅 argparse 默认值改为 M1，方便直接启动）:
    - RFDETRNano @ resolution=512（32 的倍数；多尺度 per_batch + expanded 默认开）
    - 有效批 16 = batch_size 8 x grad_accum_steps 2
    - lr = lr_encoder = 1e-4, epochs<=100, early_stopping_patience=25, seed=13
    - use_ema=True, compute_train_metrics=True, compute_val_loss=True, run_test=False

ACM 增量（默认 --acm 开启；--no-acm 退回纯 M1 基线路径，代码路径与
train_ssdd.py 逐位一致，用于对照）:
    - 训练图以 p=0.5 概率过 ArtifactInjector（鬼影/旁瓣，InjectConfig 默认参数），
      物理 GT 框不变，target 附加 artefact_boxes(归一化 cxcywh) / artefact_source；
      valid/test 不注入；
    - 匈牙利匹配在 [物理GT | 伪影辅助列] 联合代价矩阵上做：物理列用原代价
      (cls+bbox+giou)，伪影列只用框代价（乘 lam_art）；
    - PV 头 nn.Linear(d_model, 2) 挂在 model 上，BCE 监督（λ2=pv_weight=1.0，
      只对匹配上的 query：物理→0 / 伪影→1），参数 pv_head.* 随 checkpoint 保存；
    - 检测损失只在物理匹配上计算，数值路径与基线 SetCriterion 一致。

用法:
    python train_acm.py --dataset_dir /root/autodl-tmp/data/ssdd_roboflow \
        --output_dir /root/autodl-tmp/rfdetr_ssdd/output_acm_nano_s13
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ -> sardetr 可导入

from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.utilities.reproducibility import seed_all

from sardetr.training.acm_setup import install_acm

VARIANTS = {
    "nano": RFDETRNano,
    "small": RFDETRSmall,
    "medium": RFDETRMedium,
    "base": RFDETRBase,
    "large": RFDETRLarge,
}
# resolution 必须整除 patch_size * num_windows
STRIDE = {"nano": 32, "small": 32, "medium": 32, "base": 56, "large": 32}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True, help="Roboflow 布局数据根目录(含 train/valid/test)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--variant", default="nano", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum_steps", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_encoder", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--early_stopping_patience", type=int, default=25)
    ap.add_argument("--no_multi_scale", action="store_true",
                    help="关闭多尺度（省约 40%% 时间）")
    ap.add_argument("--no_early_stopping", action="store_true")
    ap.add_argument("--resume", default=None, help="显式指定 ckpt；缺省时自动找 last.ckpt")
    # ---- ACM 开关与超参 ----
    ap.add_argument("--acm", action=argparse.BooleanOptionalAction, default=True,
                    help="启用 ACM 伪影感知匹配（默认开；--no-acm 走纯 M1 基线）")
    ap.add_argument("--acm_inject_prob", type=float, default=0.5,
                    help="每张训练图的伪影注入概率 p（默认 0.5）")
    ap.add_argument("--acm_lam_art", type=float, default=1.0,
                    help="伪影辅助列代价乘子（默认 1.0 = 严格只用框代价）")
    ap.add_argument("--acm_pv_weight", type=float, default=1.0,
                    help="PV 头 BCE 损失权重 λ2（默认 1.0）")
    ap.add_argument("--acm_inject_seed", type=int, default=42,
                    help="注入 RNG 种子（主进程/冒烟；worker 内自动重播种）")
    ap.add_argument("--acm_inject_only", action="store_true",
                    help="消融：注入图像但丢弃伪影标签（无联合辅助列，伪影当背景负样本）；"
                         "自动置 pv_weight=0（无伪影匹配可监督 PV 头）")
    return ap.parse_args()


def main():
    a = parse_args()

    if a.acm_inject_only and not a.acm:
        raise SystemExit("--acm_inject_only 需要 --acm（默认开）")
    inject_only = a.acm and a.acm_inject_only
    pv_weight = 0.0 if inject_only else a.acm_pv_weight

    stride = STRIDE[a.variant]
    if a.resolution % stride != 0:
        raise SystemExit(
            f"resolution={a.resolution} 必须被 {a.variant} 的 patch*windows={stride} 整除。")

    print("=" * 60)
    print(f"RF-DETR {a.variant} | SSDD 单类舰船检测 | resolution={a.resolution}"
          f" | seed={a.seed}")
    print(f"有效批 = {a.batch_size} x {a.grad_accum_steps} = {a.batch_size * a.grad_accum_steps}")
    print(f"多尺度: {'OFF' if a.no_multi_scale else 'per_batch + expanded'}")
    print(f"ACM:    {'ON (p=%.2f, lam_art=%.2f, pv_weight=%.2f%s)' % (a.acm_inject_prob, a.acm_lam_art, pv_weight, ', inject-only' if inject_only else '') if a.acm else 'OFF（纯 M1 基线）'}")
    print("=" * 60)

    seed_all(a.seed)
    cls = VARIANTS[a.variant]
    model = cls(num_classes=1, resolution=a.resolution)
    model.model_config.model_name = cls.__name__

    extra = {}
    if a.no_multi_scale:
        extra["multi_scale"] = False

    # 与 train_ssdd.py 完全一致的 TrainConfig（M1 配方）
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
        notes={"project": "SSDD SAR ship ACM (SP-DETR)", "variant": a.variant,
               "resolution": a.resolution, "acm": bool(a.acm),
               "acm_inject_prob": a.acm_inject_prob, "acm_lam_art": a.acm_lam_art,
               "acm_pv_weight": pv_weight, "acm_inject_seed": a.acm_inject_seed,
               "acm_inject_only": bool(inject_only)},
        **extra,
    )

    datamodule = RFDETRDataModule(model.model_config, train_config)
    model_module = RFDETRModelModule(model.model_config, train_config)

    # ---- ACM 装配：PV 头 + criterion/matcher 交换 + 训练集注入 patch。
    # 必须在 trainer.fit 之前（criterion 影响 training_step；build_dataset
    # patch 需在 datamodule.setup("fit") 之前全局生效）。----
    if a.acm:
        install_acm(
            model_module,
            lam_art=a.acm_lam_art,
            pv_weight=pv_weight,
            inject_prob=a.acm_inject_prob,
            inject_seed=a.acm_inject_seed,
            drop_artefact_labels=inject_only,
        )
        if inject_only:
            print("[acm] inject-only 消融：注入照常、伪影标签置空（无联合辅助列，"
                  "伪影当背景负样本），pv_weight 强制 0")
        print("[acm] 已装配：pv_head(pv_head.*) + ArtefactConsistentCriterion/Matcher"
              f" + 训练集注入(p={a.acm_inject_prob})；weight_dict 增 loss_pv={pv_weight}")

    trainer = build_trainer(train_config, model.model_config)

    resume = a.resume
    if resume is None:
        # RF-DETR build_trainer 的续训点：Lightning ModelCheckpoint(filename="last")
        # -> last.ckpt（checkpoint_interval 默认 10 != 1 时启用；远程产物目录已证实，
        # train_ssdd.py 引用的 checkpoint_last.pth 实际不存在）。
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
    if a.acm:
        print(f"  评估:    python remote/eval_acm.py --dataset_dir <DATA> "
              f"--output_dir {a.output_dir} --variant {a.variant} --resolution {a.resolution}")
    print("=" * 60)


if __name__ == "__main__":
    main()
