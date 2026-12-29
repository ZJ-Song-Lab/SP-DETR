# -*- coding: utf-8 -*-
"""生成 RF-DETR 学生模型的空间量化误差对比图。

误差不是响应热力图：在同一 backbone 输出层，对 FP32 特征做逐通道对称
伪量化，再计算每个空间位置的通道平均绝对误差。四档量化共享同一色标，
误差层使用浅黄—橙—深红单向色图，不与灰色底图混成灰色遮罩。
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import colors, font_manager, ticker
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from PIL import Image
from rfdetr.config import RFDETRNanoConfig, TrainConfig
from rfdetr.training import RFDETRModelModule
from rfdetr.utilities.tensors import NestedTensor

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
SCENES = [
    ("小船场景", "001031.jpg"),
    ("小船场景", "001049.jpg"),
    ("小船场景", "001101.jpg"),
    ("近岸场景", "000011.jpg"),
    ("近岸场景", "000249.jpg"),
    ("近岸场景", "000731.jpg"),
]
QUALITY_LABELS = ["较差的效果", "好一点的", "好的", "最好的"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path,
                    default=CODE_DIR / "remote_artifacts/output_nano_s7/checkpoint_best_ema.pth")
    ap.add_argument("--dataset", type=Path, default=CODE_DIR / "dataset_ssdd/test")
    ap.add_argument("--output-dir", type=Path, default=ROOT_DIR)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--bits", type=int, nargs=4, default=[4, 5, 6, 8],
                    metavar=("B1", "B2", "B3", "B4"))
    ap.add_argument("--calibration-percentile", type=float, default=99.9,
                    help="逐通道对称量化校准百分位，默认 99.9")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return ap.parse_args()


def configure_font():
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.family"] = name
            break
        except ValueError:
            continue
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42


def load_student(checkpoint: Path, resolution: int, device: torch.device):
    """只从本地最优权重构建学生模型，不下载 COCO/DINOv2 预训练权重。"""
    model_config = RFDETRNanoConfig(
        num_classes=1, resolution=resolution, pretrain_weights=None,
    )
    train_config = TrainConfig(
        dataset_file="roboflow", dataset_dir=str(CODE_DIR / "dataset_ssdd"),
        output_dir=tempfile.gettempdir(), epochs=1, batch_size=1, num_workers=0,
        class_names=["ship"], tensorboard=False,
    )
    module = RFDETRModelModule(model_config, train_config, load_encoder_weights=False)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    module.model.load_state_dict(state, strict=True)
    return module.model.eval().to(device), ckpt.get("args", {})


def coco_index(dataset: Path):
    data = json.loads((dataset / "_annotations.coco.json").read_text(encoding="utf-8"))
    images = {item["file_name"]: item for item in data["images"]}
    annotations = {}
    for ann in data["annotations"]:
        annotations.setdefault(ann["image_id"], []).append(ann)
    return images, annotations


def preprocess(image: Image.Image, resolution: int):
    resized = image.convert("RGB").resize((resolution, resolution), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def display_sar(image: Image.Image):
    """仅改善显示对比度；误差数值始终来自原始预处理后的模型特征。"""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    lo, hi = np.percentile(gray, [0.5, 99.5])
    gray = np.clip((gray - lo) / max(hi - lo, 1.0), 0, 1)
    return np.repeat(gray[..., None], 3, axis=2)


def quantize_per_channel(feature: torch.Tensor, bits: int, calibration_percentile: float):
    """逐通道百分位校准的有符号对称伪量化，包含舍入与截断误差。"""
    qmax = 2 ** (bits - 1) - 1
    magnitude = feature.detach().float().abs().flatten(2)
    threshold = torch.quantile(
        magnitude, calibration_percentile / 100.0, dim=2, keepdim=True
    ).unsqueeze(-1)
    scale = (threshold / qmax).clamp_min(1e-12)
    quantized = torch.round(feature / scale).clamp(-qmax, qmax) * scale
    # [1,C,H,W] -> [H,W]：逐位置通道平均绝对差异，而非激活强度。
    error = (quantized - feature).abs().mean(dim=1)[0]
    return error.cpu().numpy().astype(np.float32)


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def choose_zoom(boxes, width, height):
    target = min(boxes, key=lambda b: b[2] * b[3])
    x, y, w, h = target
    side = float(np.clip(2.2 * max(w, h), 80, 180))
    cx, cy = x + w / 2, y + h / 2
    left = float(np.clip(cx - side / 2, 0, max(0, width - side)))
    top = float(np.clip(cy - side / 2, 0, max(0, height - side)))
    side = min(side, width, height)
    return target, [left, top, left + side, top + side]


def add_boxes(ax, boxes, color="#39ff14", linewidth=1.1):
    for x, y, w, h in boxes:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color,
                               linewidth=linewidth, zorder=5))


def overlay(base, error, norm, cmap):
    up = cv2.resize(error, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cmap(norm(up))[..., :3]
    # SAR 仅保留微弱纹理用于定位；误差颜色占主导，避免形成灰色遮罩。
    return np.clip(0.10 * base + 0.90 * heat, 0, 1)


def add_inset(ax, rendered, zoom, base_image, boxes):
    left, top, right, bottom = [int(round(v)) for v in zoom]
    crop = rendered[top:bottom, left:right]
    # 放大框避开目标所在侧，尽量不遮挡船体。
    loc = "lower left" if (left + right) / 2 > base_image.width * 0.55 else "lower right"
    axins = inset_axes(ax, width="38%", height="38%", loc=loc, borderpad=0.65)
    axins.imshow(crop, interpolation="bilinear")
    axins.set_xticks([])
    axins.set_yticks([])
    for spine in axins.spines.values():
        spine.set_edgecolor("#ffd166")
        spine.set_linewidth(1.8)
    # 在放大图中同步绘制 GT；坐标转换到裁剪窗口。
    for x, y, w, h in boxes:
        bx1, by1, bx2, by2 = x - left, y - top, x + w - left, y + h - top
        if bx2 >= 0 and by2 >= 0 and bx1 < crop.shape[1] and by1 < crop.shape[0]:
            axins.add_patch(Rectangle((bx1, by1), w, h, fill=False,
                                      edgecolor="#39ff14", linewidth=1.0))
    ax.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False,
                           edgecolor="#ffd166", linewidth=1.5, zorder=6))
    return axins


def main():
    args = parse_args()
    configure_font()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    print(f"[device] {device}")
    model, train_args = load_student(args.checkpoint, args.resolution, device)
    print(f"[model] {args.checkpoint.name}; resolution={args.resolution}")
    images, annotations = coco_index(args.dataset)

    records = []
    all_errors = []
    with torch.inference_mode():
        for category, filename in SCENES:
            item = images[filename]
            boxes = [ann["bbox"] for ann in annotations[item["id"]]]
            image = Image.open(args.dataset / filename).convert("RGB")
            tensor = preprocess(image, args.resolution).to(device)
            # 与编码器/解码器共享的 backbone 输出：Nano 为 stride 16。
            mask = torch.zeros((1, args.resolution, args.resolution), dtype=torch.bool, device=device)
            features, _, _ = model.backbone(NestedTensor(tensor, mask))
            feature = features[-1].tensors.float()
            errors = [quantize_per_channel(feature, bits, args.calibration_percentile)
                      for bits in args.bits]
            target, zoom = choose_zoom(boxes, image.width, image.height)
            print(f"[feature] {filename}: {tuple(feature.shape)}; "
                  f"MAE={[round(float(e.mean()), 6) for e in errors]}")
            records.append({
                "category": category, "filename": filename, "image": image,
                "base": display_sar(image), "boxes": boxes, "target": target,
                "zoom": zoom, "errors": errors, "feature_shape": list(feature.shape),
            })
            all_errors.extend(e.ravel() for e in errors)

    pooled = np.concatenate(all_errors)
    vmax = float(np.percentile(pooled, 99.5))
    norm = colors.Normalize(vmin=0.0, vmax=vmax, clip=True)
    cmap = plt.get_cmap("YlOrRd")
    print(f"[color] shared MAE range: 0 .. {vmax:.6f} (99.5th percentile)")

    fig, axes = plt.subplots(6, 5, figsize=(16.2, 20.6))
    plt.subplots_adjust(left=0.075, right=0.992, top=0.922, bottom=0.095,
                        wspace=0.035, hspace=0.065)
    titles = ["SAR 图像与 GT"] + [f"{label}\n({bits}-bit)" for label, bits in zip(QUALITY_LABELS, args.bits)]
    for j, title in enumerate(titles):
        axes[0, j].set_title(title, fontsize=15, fontweight="bold", pad=11)

    scene_metadata = []
    for i, rec in enumerate(records):
        rendered = [rec["base"]] + [overlay(rec["base"], e, norm, cmap) for e in rec["errors"]]
        for j, ax in enumerate(axes[i]):
            ax.imshow(rendered[j], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            add_boxes(ax, rec["boxes"])
            add_inset(ax, rendered[j], rec["zoom"], rec["image"], rec["boxes"])
            for spine in ax.spines.values():
                spine.set_visible(False)
        center_y = (axes[i, 0].get_position().y0 + axes[i, 0].get_position().y1) / 2
        fig.text(0.027, center_y, f"{rec['category']} {i % 3 + 1}", rotation=90,
                 ha="center", va="center", fontsize=14, fontweight="bold")
        scene_metadata.append({
            "category": rec["category"], "file": rec["filename"],
            "feature_shape_nchw": rec["feature_shape"],
            "target_bbox_xywh": rec["target"], "zoom_box_xyxy": rec["zoom"],
            "mae": {f"{bits}bit": {
                "mean": float(e.mean()), "max": float(e.max()),
                "p95": float(np.percentile(e, 95)),
            } for bits, e in zip(args.bits, rec["errors"])},
        })

    fig.text(0.075, 0.972, "空间量化误差热力图", fontsize=23, fontweight="bold", ha="left")
    fig.text(0.075, 0.950,
             "FP32 学生特征为参照 · 共享 backbone 输出层（stride 16） · 浅黄→橙→深红：误差增大 · 绿框：GT · 黄框：局部放大",
             fontsize=11.5, color="#444444", ha="left")
    cax = fig.add_axes([0.27, 0.050, 0.46, 0.012])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cbar.set_label("逐位置通道平均绝对误差（统一色标；浅色小，深色大）", fontsize=11)
    cbar.ax.tick_params(labelsize=9)
    cbar.formatter = ticker.FormatStrFormatter("%.3f")
    cbar.update_ticks()
    fig.text(0.075, 0.018,
             f"E(x,y) = (1/C) Σc |Qb(Fc,x,y) − Fc,x,y|；逐通道 {args.calibration_percentile:g}% 百分位对称伪量化；四档共用同一学生权重，并非四套独立方法。",
             fontsize=10.5, color="#444444", ha="left")

    png = args.output_dir / "spatial_quantization_error.png"
    pdf = args.output_dir / "spatial_quantization_error.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, dpi=300, facecolor="white")
    plt.close(fig)

    metadata = {
        "figure_type": "spatial quantization error, not activation heatmap",
        "student_checkpoint": str(args.checkpoint),
        "training_args": train_args,
        "feature_layer": "model.backbone(input)[0][-1].tensors",
        "feature_stride": 16,
        "reference": "FP32 RF-DETR-Nano student feature",
        "error_definition": "mean over channels of absolute(fake_quantize(feature) - feature)",
        "quantization": f"per-channel symmetric signed activation fake quantization with {args.calibration_percentile:g}th percentile calibration; includes rounding and clipping error; no retraining",
        "columns": {f"{bits}bit": label for bits, label in zip(args.bits, QUALITY_LABELS)},
        "color_scale": {"vmin": 0.0, "vmax": vmax, "upper_percentile": 99.5, "cmap": "YlOrRd"},
        "scenes": scene_metadata,
        "note": "These four columns are controlled quantization simulations, not results from separately trained QAT/TCSR methods.",
    }
    meta_path = args.output_dir / "spatial_quantization_error_metadata.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[saved] {png}\n[saved] {pdf}\n[saved] {meta_path}")


if __name__ == "__main__":
    main()
