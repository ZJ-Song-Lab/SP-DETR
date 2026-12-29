#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 ACM checkpoint 在 valid / test 上输出 COCO results（PV 抑制 + 未抑制双版本）。

不使用 trainer（避免 RF-DETR COCO 回调只出 mAP 不出原始框），手动推理循环：
    ship_score = cls_score * (1 - p_artefact(query))
    p_artefact 来自 model.pv_head（nn.Linear(d_model, 2) 的 sigmoid 第 1 类），
    特征为 transformer hook stash 的最终解码层 hs[-1]（见 sardetr/models/pv_head.py）。

checkpoint 兼容两种格式（strict=False 加载，自动报告 pv_head.* 是否加载）:
    - BestModelCallback 产物: {"model": <原始键 state_dict>, ...}
    - Lightning checkpoint:   {"state_dict": {"model.xxx": ...}}

输出（每个 split 两个文件，标准 COCO results: image_id/category_id=0/bbox xywh/score）:
    <output_dir>/coco_results_<split>.json            PV 抑制版（score 已乘 1-p）
    <output_dir>/coco_results_<split>_nosuppress.json 未抑制版（原始 cls score）

用法:
    python eval_acm.py --dataset_dir /root/autodl-tmp/data/ssdd_roboflow \
        --output_dir /root/autodl-tmp/rfdetr_ssdd/output_acm_nano_s13 \
        --variant nano --resolution 512
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ -> sardetr 可导入

from rfdetr import RFDETRBase, RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.config import TrainConfig
from rfdetr.models.postprocess import PostProcess
from rfdetr.training import RFDETRDataModule, RFDETRModelModule
from rfdetr.utilities.tensors import PackedTargets

from sardetr.models.pv_head import attach_pv_head, pv_artefact_prob

VARIANTS = {
    "nano": RFDETRNano, "small": RFDETRSmall, "medium": RFDETRMedium,
    "base": RFDETRBase, "large": RFDETRLarge,
}
STRIDE = {"nano": 32, "small": 32, "medium": 32, "base": 56, "large": 32}
SPLIT_DIR = {"val": "valid", "test": "test"}  # roboflow 目录名


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--variant", default="nano", choices=list(VARIANTS))
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=None,
                    help="每个 split 只评估前 N 张（快速冒烟；正式评估勿用）")
    ap.add_argument("--ckpt", default=None, help="缺省用 output_dir/checkpoint_best_total.pth")
    ap.add_argument("--device", default="auto", help="auto/cuda/cpu")
    return ap.parse_args()


def load_model_state(ckpt_path: str) -> dict:
    """读 checkpoint，统一为 LWDETR 原始键的 state_dict。"""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return dict(ckpt["model"])
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = dict(ckpt["state_dict"])
        if any(k.startswith("model.") for k in sd):
            return {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        return sd
    return dict(ckpt)


def coco_map_if_possible(gt_json: Path, results: list[dict]) -> float | None:
    """best-effort mAP50:95（pycocotools 缺失或类别不匹配时跳过，json 照常输出）。"""
    if not results or not gt_json.exists():
        return None
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        print("  [warn] 未安装 pycocotools，跳过 mAP 计算")
        return None
    coco_gt = COCO(str(gt_json))
    cat_ids = sorted(coco_gt.getCatIds())
    if 0 not in cat_ids:
        print(f"  [warn] GT 类别 id {cat_ids} 不含 0，与 results 的 category_id=0 不匹配，跳过 mAP")
        return None
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return float(ev.stats[0])


def run_split(model_module, datamodule, split: str, device, out_dir: Path, gt_root: Path,
              limit: int | None = None):
    """对单个 split 跑 PV 抑制/未抑制双版本推理并写 json（limit 仅取前 N 张，冒烟用）。"""
    stage = "validate" if split == "val" else "test"
    datamodule.setup(stage)
    loader = datamodule.val_dataloader() if split == "val" else datamodule.test_dataloader()
    model = model_module.model

    results_sup: list[dict] = []
    results_raw: list[dict] = []
    n_img = 0
    with torch.no_grad():
        for samples, targets in loader:
            if limit is not None and n_img >= limit:
                break
            samples = samples.to(device)
            if isinstance(targets, PackedTargets):
                targets = targets.to_list(device)
            else:
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            outputs = model(samples)  # eval 模式：无 targets，Q=num_queries
            out_logits, out_bbox = outputs["pred_logits"], outputs["pred_boxes"]
            scores, labels, topk_boxes = model_module.postprocess._select_topk(out_logits)
            orig_sizes = torch.stack([t["orig_size"] for t in targets]).to(device)
            boxes = PostProcess._gather_and_scale_boxes(out_bbox, topk_boxes, orig_sizes)
            p_art = pv_artefact_prob(model)  # [bs, Q]（transformer hook stash 的最终层特征）

            for b, t in enumerate(targets):
                image_id = int(t["image_id"].reshape(-1)[0].item())
                pa = p_art[b]
                n_img += 1
                for k in range(scores.shape[1]):
                    q = int(topk_boxes[b, k])
                    cls_score = float(scores[b, k])
                    x1, y1, x2, y2 = boxes[b, k].tolist()
                    bbox = [x1, y1, x2 - x1, y2 - y1]
                    results_raw.append({"image_id": image_id, "category_id": 0,
                                        "bbox": bbox, "score": cls_score})
                    results_sup.append({"image_id": image_id, "category_id": 0,
                                        "bbox": bbox,
                                        "score": cls_score * (1.0 - float(pa[q]))})

    f_sup = out_dir / f"coco_results_{split}.json"
    f_raw = out_dir / f"coco_results_{split}_nosuppress.json"
    f_sup.write_text(json.dumps(results_sup), encoding="utf-8")
    f_raw.write_text(json.dumps(results_raw), encoding="utf-8")
    print(f"  [{split}] {n_img} 张图，各 {len(results_sup)} 条检测 ->")
    print(f"    PV 抑制版:   {f_sup}")
    print(f"    未抑制版:    {f_raw}")

    gt_json = gt_root / SPLIT_DIR[split] / "_annotations.coco.json"
    print(f"  [{split}] PV 抑制版 mAP50:95:")
    m_sup = coco_map_if_possible(gt_json, results_sup)
    print(f"  [{split}] 未抑制版  mAP50:95:")
    m_raw = coco_map_if_possible(gt_json, results_raw)
    return m_sup, m_raw


def main():
    a = parse_args()
    assert a.resolution % STRIDE[a.variant] == 0, "resolution 必须整除步距"

    device = torch.device(
        "cuda" if (a.device == "auto" and torch.cuda.is_available())
        else ("cuda" if a.device == "cuda" else "cpu")
    )
    ckpt_path = a.ckpt or str(Path(a.output_dir) / "checkpoint_best_total.pth")
    print(f"[eval-acm] 加载权重: {ckpt_path} | device={device}")

    cls = VARIANTS[a.variant]
    model = cls(num_classes=1, resolution=a.resolution)
    model.model_config.model_name = cls.__name__

    train_config = TrainConfig(
        dataset_file="roboflow",
        dataset_dir=a.dataset_dir,
        output_dir=a.output_dir,
        epochs=1,                  # 仅构建模块，不影响评估
        batch_size=a.batch_size,
        num_workers=a.num_workers,
        class_names=["ship"],
        tensorboard=False,
        progress_bar="tqdm",
    )

    datamodule = RFDETRDataModule(model.model_config, train_config)
    model_module = RFDETRModelModule(model.model_config, train_config)

    # PV 头 + 解码特征 hook（推理读 p_artefact 必需；幂等）
    attach_pv_head(model_module.model)

    sd = load_model_state(ckpt_path)
    missing, unexpected = model_module.model.load_state_dict(sd, strict=False)
    pv_keys = [k for k in sd if k.startswith("pv_head.")]
    pv_missing = [k for k in missing if k.startswith("pv_head.")]
    print(f"[eval-acm] state_dict: ckpt {len(sd)} 键；pv_head 键 {len(pv_keys)} 个"
          f"（未加载: {len(pv_missing)}），missing {len(missing)} / unexpected {len(unexpected)}")
    if pv_missing:
        print(f"[eval-acm][warn] PV 头参数未加载: {pv_missing}——该 ckpt 不是 ACM 训练产物？"
              " p_artefact 将是随机初始化输出。")

    model_module.model.to(device).eval()

    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_root = Path(a.dataset_dir)
    summary = {}
    for split in a.splits:
        print(f"\n========== {split} 集 PV 抑制评估 ==========")
        summary[split] = run_split(model_module, datamodule, split, device, out_dir,
                                   gt_root, limit=a.limit)

    print("\n[eval-acm] mAP50:95 汇总 (PV抑制, 未抑制):")
    for split, (m_sup, m_raw) in summary.items():
        print(f"  {split}: {m_sup}, {m_raw}")


if __name__ == "__main__":
    main()
