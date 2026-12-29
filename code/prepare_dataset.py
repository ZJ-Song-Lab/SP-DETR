# -*- coding: utf-8 -*-
"""SSDD -> RF-DETR Roboflow 目录布局转换 + 打包。

源数据（D:\\yolo\\data\\SSDD）:
    images/train/*.png  images/val/*.png  images/test/*.png
    annotations/instances_train.json / instances_val.json / instances_test.json

目标布局（RF-DETR dataset_file="roboflow" 的硬性要求，注意 val -> valid）:
    dataset_ssdd/train/_annotations.coco.json + 图片
    dataset_ssdd/valid/_annotations.coco.json + 图片
    dataset_ssdd/test/_annotations.coco.json  + 图片

处理规则（与 RF-DETR 数据加载兼容）:
    - category_id 保持 0（Robofow 加载路径 remap_category_ids=True，单类 {0:0} 无冲突），
      supercategory 设为自身名字（filter_parent_categories 会保留）
    - 丢弃 iscrowd=1、退化框（w<1 或 h<1）
    - bbox 越界裁剪到图像范围内，area 按裁剪后重算
    - file_name 缺失的图片整体跳过（连同其标注）

用法:
    python prepare_dataset.py                # 转换到 code/dataset_ssdd 并打包 tar.gz
    python prepare_dataset.py --no-pack      # 只转换不打包
"""
import argparse
import json
import shutil
import tarfile
from pathlib import Path

SRC = Path(r"D:\yolo\data\SSDD")
DST = Path(r"D:\3-dinghuibianyuan\code\dataset_ssdd")
TAR_PATH = Path(r"D:\3-dinghuibianyuan\code\ssdd_roboflow.tar.gz")

# COCO split -> Roboflow 目录名（val 必须叫 valid）
SPLIT_MAP = {"train": "train", "val": "valid", "test": "test"}


def convert_split(src_split: str, dst_split: str) -> dict:
    ann_file = SRC / "annotations" / f"instances_{src_split}.json"
    img_dir = SRC / "images" / src_split
    dst_dir = DST / dst_split
    dst_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(ann_file.read_text(encoding="utf-8"))
    stats = {"split": dst_split, "img_total": len(data["images"]), "img_kept": 0,
             "ann_total": len(data["annotations"]), "ann_kept": 0, "dropped": []}

    kept_images = []
    for img in data["images"]:
        src_img = img_dir / img["file_name"]
        if not src_img.exists():
            stats["dropped"].append(f"缺图: {src_split}/{img['file_name']}")
            continue
        kept_images.append(img)
        dst_img = dst_dir / img["file_name"]
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

    valid_img_ids = {im["id"] for im in kept_images}
    kept_anns = []
    for ann in data["annotations"]:
        if ann["image_id"] not in valid_img_ids:
            continue
        if ann.get("iscrowd", 0) == 1:
            stats["dropped"].append(f"iscrowd: img={ann['image_id']}")
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        img = next(im for im in kept_images if im["id"] == ann["image_id"])
        W, H = float(img["width"]), float(img["height"])
        # 裁剪到图像内
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        w2, h2 = x2 - x1, y2 - y1
        if w2 < 1 or h2 < 1:
            stats["dropped"].append(f"退化框: img={ann['image_id']} bbox={ann['bbox']}")
            continue
        kept_anns.append({
            "id": ann["id"],
            "image_id": ann["image_id"],
            "category_id": ann["category_id"],
            "bbox": [round(x1, 2), round(y1, 2), round(w2, 2), round(h2, 2)],
            "area": round(w2 * h2, 2),
            "iscrowd": 0,
        })

    out = {
        "images": kept_images,
        "annotations": kept_anns,
        "categories": [{"id": 0, "name": "ship", "supercategory": "ship"}],
    }
    (dst_dir / "_annotations.coco.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8"
    )
    stats["img_kept"] = len(kept_images)
    stats["ann_kept"] = len(kept_anns)
    return stats


def small_object_ratio(stats_by_split: dict) -> float:
    """COCO 小目标（面积 < 32x32）占比，帮助判断分辨率选择。"""
    total = small = 0
    for split in SPLIT_MAP.values():
        data = json.loads((DST / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        for a in data["annotations"]:
            total += 1
            if a["area"] < 32 * 32:
                small += 1
    return small / max(total, 1)


def pack_tar():
    if TAR_PATH.exists():
        TAR_PATH.unlink()
    with tarfile.open(TAR_PATH, "w:gz") as tar:
        for split in SPLIT_MAP.values():
            tar.add(DST / split, arcname=f"ssdd_roboflow/{split}")
    print(f"\n[pack] {TAR_PATH} ({TAR_PATH.stat().st_size/1e6:.1f} MB)")


def main():
    global SRC, DST
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--dst", default=str(DST))
    ap.add_argument("--no-pack", action="store_true", help="只转换不打包")
    a = ap.parse_args()

    SRC, DST = Path(a.src), Path(a.dst)

    if not SRC.exists():
        raise SystemExit(f"数据集不存在: {SRC}（请确认 SSDD 路径）")

    all_stats = []
    for src_split, dst_split in SPLIT_MAP.items():
        stats = convert_split(src_split, dst_split)
        all_stats.append(stats)
        print(f"[{dst_split:5s}] 图片 {stats['img_kept']}/{stats['img_total']}, "
              f"标注 {stats['ann_kept']}/{stats['ann_total']}, 丢弃 {len(stats['dropped'])}")
        for d in stats["dropped"][:10]:
            print(f"         - {d}")

    print(f"\n小目标占比(COCO<32^2): {small_object_ratio(all_stats)*100:.1f}%")
    print("转换完成 ->", DST)

    if not a.no_pack:
        pack_tar()
        print("上传方式: python run_upload.py data")


if __name__ == "__main__":
    main()
