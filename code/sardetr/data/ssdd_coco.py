# SPDX-License-Identifier: Apache-2.0
"""Official-SSDD → COCO 转换与数据准备说明。

数据来源（论文 4.1 节约定）:
    git clone https://github.com/TianwenZhang0825/Official-SSDD
    官方仓库提供 VOC 格式标注（Annotations/*.xml + JPEGImages/）与论文标准 50/50 训练测试划分
    （ImageSets 下的 txt 列表）。SSDD 共 1160 图 / 2456 舰实例，单类别 ship。

    注：本机 D:\\yolo\\data\\SSDD 已是 COCO 布局（instances_{train,val,test}.json），
    可直接用 prepare_dataset.py 转 Roboflow 布局；本模块用于从官方原始格式重建。

转换:
    python -m sardetr.data.ssdd_coco --ssdd_root <Official-SSDD> --out_dir <out>
输出 instances_{train,val,test}.json（若官方无 val 划分，则从 train 中再切 10% 作 val，种子固定）。
"""
from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _parse_voc(xml_path: Path) -> list[dict]:
    """解析单个 VOC 标注，返回 [{'bbox': xyxy, 'difficult': bool}]。"""
    root = ET.parse(xml_path).getroot()
    objs = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name not in ("ship", "boat", "vessel"):
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xyxy = [float(box.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax")]
        if xyxy[2] - xyxy[0] < 1 or xyxy[3] - xyxy[1] < 1:
            continue
        objs.append({"bbox": xyxy, "difficult": bool(int(obj.findtext("difficult") or 0))})
    return objs


def load_split(ssdd_root: Path) -> dict[str, list[str]]:
    """读取官方划分；缺 val 时从 train 切 10%（seed=42）。"""
    sets_dir = ssdd_root / "ImageSets"
    split: dict[str, list[str]] = {}
    for split_name, candidates in {
        "train": ("train.txt", "trainval.txt"),
        "test": ("test.txt",),
    }.items():
        for c in candidates:
            p = sets_dir / c
            if p.exists():
                split[split_name] = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
                break
    if "train" in split and "val" not in split:
        rng = random.Random(42)
        names = split["train"][:]
        rng.shuffle(names)
        n_val = max(1, int(len(names) * 0.1))
        split["val"] = sorted(names[:n_val])
        split["train"] = sorted(names[n_val:])
    return split


def convert(ssdd_root: str | Path, out_dir: str | Path) -> None:
    ssdd_root, out_dir = Path(ssdd_root), Path(out_dir)
    img_dir = ssdd_root / "JPEGImages"
    ann_dir = ssdd_root / "Annotations"
    assert img_dir.is_dir(), f"未找到 {img_dir}"
    split = load_split(ssdd_root)
    assert split, f"{ssdd_root}/ImageSets 下未找到 train/test 划分文件"

    all_names = sorted(p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    ann_ids = {p.stem for p in ann_dir.glob("*.xml")}
    categories = [{"id": 0, "name": "ship", "supercategory": "ship"}]

    for split_name, names in split.items():
        names = [n for n in names if n in ann_ids]
        images, anns = [], []
        for img_id, stem in enumerate(names):
            objs = _parse_voc(ann_dir / f"{stem}.xml")
            ext = next((p.suffix for p in img_dir.iterdir()
                        if p.stem == stem and p.suffix.lower() in IMG_EXTS), ".jpg")
            images.append({"id": img_id, "file_name": stem + ext})
            for ann_id, o in enumerate(objs):
                x1, y1, x2, y2 = o["bbox"]
                anns.append({"id": len(anns), "image_id": img_id, "category_id": 0,
                             "bbox": [x1, y1, x2 - x1, y2 - y1],
                             "area": (x2 - x1) * (y2 - y1),
                             "iscrowd": int(o["difficult"])})
        out = {"images": images, "annotations": anns, "categories": categories}
        (Path(out_dir)).mkdir(parents=True, exist_ok=True)
        out_path = Path(out_dir) / f"instances_{split_name}.json"
        out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"[{split_name:5s}] 图 {len(images)}（可用 {len(names)}/{len(all_names)}），实例 {len(anns)} -> {out_path}")

    print("下一步: python prepare_dataset.py --src <instances_{train,val,test}.json 所在根> 或直接训练")


def main() -> None:
    ap = argparse.ArgumentParser(description="Official-SSDD(VOC) → COCO 转换")
    ap.add_argument("--ssdd_root", required=True, help="Official-SSDD 仓库根目录")
    ap.add_argument("--out_dir", required=True, help="输出目录")
    a = ap.parse_args()
    convert(a.ssdd_root, a.out_dir)


if __name__ == "__main__":
    main()
