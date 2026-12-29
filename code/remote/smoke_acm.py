#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACM 伪影感知匹配——最小闭环本地冒烟（CPU 或 RTX 3050）。

Phase 1 手动训练闭环（不经 Lightning，直接驱动 model + criterion）:
    RFDETRNano@384(可调) + install_acm -> datamodule.setup("fit") ->
    断言 train 数据集已被注入包装、valid 未包装 ->
    取 dataset_ssdd train 前 16 张（batch 2 x 8 批，num_workers=0）->
    AdamW 手动跑 ~12 个 optimizer step（3 轮过 8 批）->
    检查: 注入确实发生、loss 全有限、loss_pv 有下降趋势、无 shape/设备错误。
    （多尺度 PER_BATCH 是 LightningModule 的 on_train_batch_start 逻辑，
    手动环不做缩放，冒烟分辨率固定。）

Phase 1.5 推理路径: eval 模式下跑一个 batch，验证 pv_artefact_prob
    （transformer hook stash -> hs[-1] -> pv_head）形状与数值正常。

Phase 2 mini trainer.fit: build_trainer(max_epochs=1, limit_train_batches=2,
    limit_val_batches=2)，验证 Lightning 集成（含 EMA 深拷贝路径）+
    checkpoint_best_total.pth / last.ckpt 均含 pv_head.* 键。

stdout/stderr 全程 tee 到 runs/acm_smoke/smoke_log.txt。
用法:
    python remote/smoke_acm.py --dataset_dir d:/3-dinghuibianyuan/code/dataset_ssdd
        [--resolution 384] [--batch_size 2] [--device auto] [--steps 12]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ -> sardetr 可导入

from rfdetr import RFDETRNano, RFDETRSmall
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
from rfdetr.utilities.reproducibility import seed_all
from rfdetr.utilities.tensors import PackedTargets

from sardetr.data.acm_inject import ArtefactTransformWrap
from sardetr.models.acm_criterion import ArtefactConsistentCriterion
from sardetr.models.pv_head import pv_artefact_prob
from sardetr.training.acm_setup import install_acm

VARIANTS = {"nano": RFDETRNano, "small": RFDETRSmall}
STRIDE = {"nano": 32, "small": 32}


class _Tee:
    """同时写多个流（stdout + 日志文件）。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--variant", default="nano", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--n_batches", type=int, default=8, help="预取批数（n_batches*batch_size 张图）")
    ap.add_argument("--steps", type=int, default=12, help="optimizer step 数")
    ap.add_argument("--inject_prob", type=float, default=0.5)
    ap.add_argument("--device", default="auto", help="auto/cuda/cpu")
    return ap.parse_args()


def move_batch(batch, device):
    """镜像 RFDETRDataModule.transfer_batch_to_device。"""
    samples, targets = batch
    samples = samples.to(device)
    if isinstance(targets, PackedTargets):
        targets = targets.to_list(device)
    else:
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    return samples, targets


def batch_targets_as_list(targets):
    if isinstance(targets, PackedTargets):
        return targets.to_list("cpu")
    return targets


def main():
    a = parse_args()
    assert a.resolution % STRIDE[a.variant] == 0, "resolution 必须整除步距"

    out_dir = Path(__file__).resolve().parents[1] / "runs" / "acm_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "smoke_log.txt"
    log_f = open(log_path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_f)
    sys.stderr = _Tee(sys.__stderr__, log_f)

    device = torch.device(
        "cuda" if (a.device == "auto" and torch.cuda.is_available())
        else ("cuda" if a.device == "cuda" else "cpu")
    )
    print("=" * 70)
    print(f"[smoke] device={device} | {a.variant}@{a.resolution} | bs={a.batch_size}"
          f" | steps={a.steps} | inject_prob={a.inject_prob}")
    print(f"[smoke] 日志: {log_path}")
    print("=" * 70)

    seed_all(13)

    # ---------------- 构建模型 + ACM 装配 ----------------
    cls_ = VARIANTS[a.variant]
    model = cls_(num_classes=1, resolution=a.resolution)
    model.model_config.model_name = cls_.__name__

    train_config = TrainConfig(
        dataset_file="roboflow",
        dataset_dir=a.dataset_dir,
        output_dir=str(out_dir),
        epochs=1,
        batch_size=a.batch_size,
        grad_accum_steps=1,
        num_workers=0,              # 冒烟：主进程内统计注入
        lr=1e-4,
        lr_encoder=1e-4,
        use_ema=True,               # 冒烟 EMA 深拷贝路径
        class_names=["ship"],
        compute_train_metrics=False,
        compute_val_loss=False,
        tensorboard=False,
        progress_bar=None,
        seed=13,
        notes={"smoke": "acm minimal closed loop"},
    )

    datamodule = RFDETRDataModule(model.model_config, train_config)
    model_module = RFDETRModelModule(model.model_config, train_config)

    install_acm(model_module, lam_art=1.0, pv_weight=1.0,
                inject_prob=a.inject_prob, inject_seed=42)
    assert isinstance(model_module.criterion, ArtefactConsistentCriterion), \
        "criterion 未替换为 ArtefactConsistentCriterion"
    assert isinstance(model_module.model.pv_head, nn.Linear) \
        and model_module.model.pv_head.out_features == 2, "pv_head 未正确挂载"
    print("[smoke] ACM 装配断言通过: criterion 已替换, pv_head=Linear(d_model,2)")

    datamodule.setup("fit")
    train_ds = datamodule._dataset_train
    wrap = train_ds._transforms
    assert isinstance(wrap, ArtefactTransformWrap), "train 数据集未被注入包装"
    val_wrap = getattr(datamodule._dataset_val, "_transforms", None)
    assert not isinstance(val_wrap, ArtefactTransformWrap), "valid 不应被注入包装"
    print("[smoke] 数据集断言通过: train 已包装注入, valid 未包装")

    loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=0, collate_fn=datamodule._collate_fn_train)

    # ---------------- 预取前 n_batches 批并统计注入 ----------------
    batches = []
    art_counts = []
    for i, b in enumerate(loader):
        if i >= a.n_batches:
            break
        batches.append(b)
        for t in batch_targets_as_list(b[1]):
            art_counts.append(int(t["artefact_boxes"].shape[0]))
    n_img = len(art_counts)
    injected_imgs = sum(1 for c in art_counts if c > 0)
    n_art = sum(art_counts)
    print(f"[smoke] 预取 {len(batches)} 批 / {n_img} 张图: 注入图 {injected_imgs} 张"
          f"（p={a.inject_prob} 期望 ~{n_img * a.inject_prob:.0f}）, 伪影框总数 {n_art}, "
          f"注入器统计 {dict(wrap.stats)}")
    assert n_img > 0, "没有取到任何数据"
    assert injected_imgs > 0, "注入未发生：所有预取图均无伪影（检查 inject_prob/数据管线）"

    # ---------------- Phase 1: 手动训练闭环 ----------------
    print("\n---------- Phase 1: 手动训练闭环 ----------")
    print("[smoke] 注: 冒烟用单参数组 AdamW(lr=1e-4)；正式训练由 Lightning "
          "configure_optimizers 分组（encoder/backbone lr 单列），数值路径一致。")
    model_module.model.to(device)
    model_module.model.train()
    model_module.criterion.train()
    opt = torch.optim.AdamW(model_module.model.parameters(), lr=1e-4)

    pv_hist: list[float] = []
    all_finite = True
    step = 0
    t0 = time.time()
    epochs = max(1, math.ceil(a.steps / len(batches)))
    stop = False
    for ep in range(epochs):
        if stop:
            break
        for bi, batch in enumerate(batches):
            samples, targets = move_batch(batch, device)
            outputs = model_module.model(samples, targets)
            loss_dict = model_module.criterion(outputs, targets)
            wd = model_module.criterion.weight_dict
            loss = torch.stack([loss_dict[k] * wd[k] for k in loss_dict if k in wd]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            rec = {k: float(v) for k, v in loss_dict.items()}
            total = float(loss)
            finite = math.isfinite(total) and all(math.isfinite(v) for v in rec.values())
            all_finite &= finite
            pv_hist.append(rec.get("loss_pv", float("nan")))
            print(f"[smoke] step {step:02d} ep{ep} b{bi}: loss={total:.4f}"
                  f" pv={rec.get('loss_pv', float('nan')):.4f}"
                  f" bbox={rec.get('loss_bbox', float('nan')):.4f}"
                  f" giou={rec.get('loss_giou', float('nan')):.4f}"
                  f" labels={rec.get('loss_ce', float('nan')):.4f}"
                  f" finite={finite}")
            if not finite:
                print(f"[smoke][FAIL] 非有限损失: {rec}")
            if step >= a.steps:
                stop = True
                break
    dt = time.time() - t0
    print(f"[smoke] Phase 1 完成: {step} 步, {dt:.1f}s ({dt / max(step, 1):.2f}s/step)")
    assert all_finite, "存在非有限 loss"
    assert all(math.isfinite(p) for p in pv_hist), "loss_pv 存在非有限值"

    n_head = min(4, len(pv_hist) // 2)
    if n_head >= 2:
        head_mean = sum(pv_hist[:n_head]) / n_head
        tail_mean = sum(pv_hist[-n_head:]) / n_head
        trend_ok = tail_mean < head_mean
        print(f"[smoke] PV loss 前{n_head}步均值 {head_mean:.4f} -> 后{n_head}步均值 "
              f"{tail_mean:.4f}: {'下降 PASS' if trend_ok else '未下降 WARN（步数少、注入随机，观察正式训练）'}")

    # ---------------- Phase 1.5: 推理路径（eval 模式 + PV 概率） ----------------
    print("\n---------- Phase 1.5: 推理路径检查 ----------")
    model_module.model.eval()
    with torch.no_grad():
        samples, targets = move_batch(batches[0], device)
        outputs = model_module.model(samples)
        p_art = pv_artefact_prob(model_module.model)
        q = outputs["pred_logits"].shape[1]
        assert p_art.shape == (samples.tensors.shape[0], q), \
            f"p_art 形状 {tuple(p_art.shape)} != (bs, Q={q})"
        print(f"[smoke] eval 前向 OK: Q={q}, p_art shape={tuple(p_art.shape)}, "
              f"min={float(p_art.min()):.4f} max={float(p_art.max()):.4f} "
              f"mean={float(p_art.mean()):.4f}")

    # ---------------- Phase 2: mini trainer.fit（Lightning 集成 + checkpoint） ----------------
    print("\n---------- Phase 2: mini trainer.fit ----------")
    model_module.model.train()
    model_module.criterion.train()
    trainer = build_trainer(train_config, model.model_config,
                            max_epochs=1, limit_train_batches=2, limit_val_batches=2)
    trainer.fit(model_module, datamodule=datamodule)

    ok_ckpt = True
    best = out_dir / "checkpoint_best_total.pth"
    if best.exists():
        ckpt = torch.load(best, map_location="cpu", weights_only=False)
        pv_keys = sorted(k for k in ckpt["model"] if k.startswith("pv_head."))
        print(f"[smoke] {best.name}: pv_head 键 {pv_keys}")
        ok_ckpt &= len(pv_keys) > 0
    else:
        print(f"[smoke][WARN] 未找到 {best}")
        ok_ckpt = False
    # last.ckpt：RF-DETR build_trainer 的 ModelCheckpoint(filename="last")
    #（checkpoint_interval 默认 10 != 1 时注册；Lightning 格式 state_dict 键为 "model.*"）
    last = out_dir / "last.ckpt"
    if last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        pv_keys = sorted(k for k in sd if "pv_head." in k)
        print(f"[smoke] {last.name}: pv_head 键 {pv_keys}")
        ok_ckpt &= len(pv_keys) > 0
    else:
        print(f"[smoke][WARN] 未找到 {last}")
        ok_ckpt = False
    assert ok_ckpt, "checkpoint 中缺少 pv_head.* 键（PV 参数未随 ckpt 保存）"

    print("\n" + "=" * 70)
    print("[smoke] 全部检查通过: 注入发生 / loss 有限 / PV 损失趋势已打印 / "
          "Lightning 集成 OK / checkpoint 含 pv_head.*")
    print(f"[smoke] 日志已存: {log_path}")
    print("=" * 70)
    log_f.close()


if __name__ == "__main__":
    main()
