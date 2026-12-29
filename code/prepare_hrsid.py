# -*- coding: utf-8 -*-
"""HRSID -> RF-DETR Roboflow 目录布局转换（官方 COCO 划分）。

源数据（D:\\SAR datasetS\\HRSID，本地已核验 2026-11-05）:
    annotations/train2017.json  3642 图 / 11047 框（官方训练划分）
    annotations/test2017.json   1962 图 /  5922 框（官方测试划分）
    JPEGImages/*.jpg            5604 张平铺（json 的 file_name 直接对应，800x800）
    （images/train|val|test + labels/ + output/ 是他人遗留的 YOLO 布局，不用）

目标布局（RF-DETR dataset_file="roboflow" 硬性要求，val 必须叫 valid）:
    dataset_hrsid/train/_annotations.coco.json + 图片（官方 train2017 切掉 valid）
    dataset_hrsid/valid/_annotations.coco.json + 图片（train2017 的 10% 确定性切分）
    dataset_hrsid/test/_annotations.coco.json  + 图片（官方 test2017）

处理规则（与 prepare_dataset.py / SSDD 一致）:
    - category_id 统一重映射为 0（Roboflow 加载路径 remap_category_ids=True，单类 {0:0}）
    - 丢弃 iscrowd=1、退化框（w<1 或 h<1）；bbox 越界裁剪，area 重算
    - ann 缺 id/area 字段时自动补（HRSID 原始 ann 只有 image_id/category_id/bbox）
    - 图片用硬链接（同盘 D:），失败回退复制
    - valid 划分：md5(file_name) 的 uint32 前缀 < valid_frac，确定性可复现

用法:
    python prepare_hrsid.py                # 转换到 code/dataset_hrsid
    python prepare_hrsid.py --pack         # 转换并打包 tar.gz（上传远程用）
"""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

SRC = Path(r"D:\SAR datasetS\HRSID")
DST = Path(r"D:\3-dinghuibianyuan\code\dataset_hrsid")
TAR_PATH = Path(r"D:\3-dinghuibianyuan\code\hrsID_roboflow.tar.gz")
IMG_DIR = "JPEGImages"           # 平铺图片目录
VALID_FRAC = 0.10                # train2017 切 10% 作 valid（官方无 val 划分）


def is_valid_split(file_name: str, frac: float = VALID_FRAC) -> bool:
    """确定性 valid 划分：md5(file_name) 前 4 字节 uint32 / 2^32 < frac。"""
    h = hashlib.md5(file_name.encode("utf-8")).digest()
    v = int.from_bytes(h[:4], "big") / 2**32
    return v < frac


def convert_official(split: str, dst_root: Path, valid_frac: float) -> dict:
    ann_file = SRC / "annotations" / f"{split}2017.json"
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    img_root = SRC / IMG_DIR

    stats = {"split": split, "img_total": len(data["images"]), "ann_total": len(data["annotations"]),
             "img_train": 0, "img_valid": 0, "ann_train": 0, "ann_valid": 0, "dropped": []}

    # 分流：train2017 -> (train, valid)；test2017 -> test
    out = {"train": {"images": [], "annotations": []},
           "valid": {"images": [], "annotations": []},
           "test": {"images": [], "annotations": []}}
    dst_key_main = "test" if split == "test" else "train"

    kept_ids = set()
    for img in data["images"]:
        src_img = img_root / img["file_name"]
        if not src_img.exists():
            stats["dropped"].append(f"缺图: {img['file_name']}")
            continue
        key = "test" if split == "test" else ("valid" if is_valid_split(img["file_name"], valid_frac) else "train")
        rec = {"id": img["id"], "file_name": img["file_name"],
               "width": img["width"], "height": img["height"]}
        out[key]["images"].append(rec)
        kept_ids.add((key, img["id"]))
        stats[f"img_{key}"] = stats.get(f"img_{key}", 0) + 1

    by_id = {im["id"]: im for k in out for im in out[k]["images"]}
    id2key = {im["id"]: k for k in out for im in out[k]["images"]}
    ann_id = 0
    for ann in data["annotations"]:
        iid = ann["image_id"]
        if iid not in id2key:
            continue
        if ann.get("iscrowd", 0) == 1:
            stats["dropped"].append(f"iscrowd: img={iid}")
            continue
        img = by_id[iid]
        W, H = float(img["width"]), float(img["height"])
        x, y, w, h = [float(v) for v in ann["bbox"]]
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        w2, h2 = x2 - x1, y2 - y1
        if w2 < 1 or h2 < 1:
            stats["dropped"].append(f"退化框: img={iid} bbox={ann['bbox']}")
            continue
        key = id2key[iid]
        out[key]["annotations"].append({
            "id": ann_id, "image_id": iid, "category_id": 0,
            "bbox": [round(x1, 2), round(y1, 2), round(w2, 2), round(h2, 2)],
            "area": round(w2 * h2, 2), "iscrowd": 0,
        })
        ann_id += 1
        stats[f"ann_{key}"] = stats.get(f"ann_{key}", 0) + 1

    # 写盘：json + 硬链接图片
    for key, d in out.items():
        if not d["images"]:
            continue
        dst_dir = dst_root / key
        dst_dir.mkdir(parents=True, exist_ok=True)
        for img in d["images"]:
            dst_img = dst_dir / img["file_name"]
            if not dst_img.exists():
                src_img = img_root / img["file_name"]
                try:
                    os.link(src_img, dst_img)
                except OSError:
                    shutil.copy2(src_img, dst_img)
        for img in d["images"]:
            img.pop("license", None); img.pop("url", None); img.pop("date_captured", None)
        (dst_dir / "_annotations.coco.json").write_text(
            json.dumps({"images": d["images"], "annotations": d["annotations"],
                        "categories": [{"id": 0, "name": "ship", "supercategory": "ship"}]},
                       ensure_ascii=False), encoding="utf-8")
    return stats


def small_object_ratio(dst_root: Path) -> float:
    total = small = 0
    for split in ("train", "valid", "test"):
        f = dst_root / split / "_annotations.coco.json"
        if not f.exists():
            continue
        for a in json.loads(f.read_text(encoding="utf-8"))["annotations"]:
            total += 1
            if a["area"] < 32 * 32:
                small += 1
    return small / max(total, 1)


def pack_tar():
    if TAR_PATH.exists():
        TAR_PATH.unlink()
    with tarfile.open(TAR_PATH, "w:gz") as tar:
        for split in ("train", "valid", "test"):
            tar.add(DST / split, arcname=f"hrsID_roboflow/{split}")
    print(f"\n[pack] {TAR_PATH} ({TAR_PATH.stat().st_size/1e6:.1f} MB)")


def main():
    global SRC, DST
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--dst", default=str(DST))
    ap.add_argument("--valid-frac", type=float, default=VALID_FRAC)
    ap.add_argument("--pack", action="store_true", help="转换后打包 tar.gz（上传远程用）")
    a = ap.parse_args()
    SRC, DST = Path(a.src), Path(a.dst)
    if not (SRC / "annotations" / "train2017.json").exists():
        raise SystemExit(f"HRSID 标注不存在: {SRC}")

    for split in ("train", "test"):
        stats = convert_official(split, DST, a.valid_frac)
        print(f"[{split}2017] 图 {stats['img_total']} -> train {stats.get('img_train', 0)} / "
              f"valid {stats.get('img_valid', 0)} / test {stats.get('img_test', 0)}，"
              f"框 {stats['ann_total']} -> {stats.get('ann_train', 0)}/{stats.get('ann_valid', 0)}/{stats.get('ann_test', 0)}，"
              f"丢弃 {len(stats['dropped'])}")
        for d in stats["dropped"][:10]:
            print(f"    - {d}")

    print(f"\n小目标占比(COCO<32^2): {small_object_ratio(DST)*100:.1f}%")
    print("转换完成 ->", DST)
    if a.pack:
        pack_tar()


if __name__ == "__main__":
    main()
