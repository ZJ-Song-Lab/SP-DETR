#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert the paper's fixed SSDD COCO split into Ultralytics YOLO layout.

Source: code/dataset_ssdd/{train,valid,test} (Roboflow COCO, ship=0).
Output: code/dataset_ssdd_yolo/{images,labels}/{train,val,test} + data.yaml.
The pixel files are copied byte-for-byte; boxes are converted from COCO xywh
to normalized YOLO cxcywh with clamping only.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

SPLITS = [("train", "train"), ("valid", "val"), ("test", "test")]


def convert(args) -> None:
    src_root = Path(args.src)
    dst_root = Path(args.dst)
    if dst_root.exists() and not args.overwrite:
        print(f"[skip] {dst_root} exists; pass --overwrite to rebuild")
    else:
        if dst_root.exists():
            shutil.rmtree(dst_root)
    stats = {}
    for src_split, dst_split in SPLITS:
        sd = src_root / src_split
        coco = json.loads((sd / "_annotations.coco.json").read_text(encoding="utf-8"))
        img_dst = dst_root / "images" / dst_split
        lbl_dst = dst_root / "labels" / dst_split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        by_img: dict[int, list] = {}
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            by_img.setdefault(ann["image_id"], []).append(ann)
        n_boxes = n_skipped = 0
        for im in coco["images"]:
            name = im["file_name"]
            src_img = sd / name
            if not src_img.exists():
                raise FileNotFoundError(src_img)
            shutil.copy2(src_img, img_dst / name)
            w, h = int(im["width"]), int(im["height"])
            lines = []
            for ann in by_img.get(im["id"], []):
                x, y, bw, bh = [float(v) for v in ann["bbox"]]
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
                if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                    n_skipped += 1
                    continue
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                nw = (x2 - x1) / w
                nh = (y2 - y1) / h
                cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
                nw, nh = min(max(nw, 0.0), 1.0), min(max(nh, 0.0), 1.0)
                lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                n_boxes += 1
            (lbl_dst / f"{Path(name).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        stats[dst_split] = {
            "images": len(coco["images"]),
            "boxes": n_boxes,
            "skipped_degenerate": n_skipped,
        }
    yaml = dst_root / "data.yaml"
    yaml.write_text(
        f"path: {dst_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n  0: ship\n",
        encoding="utf-8",
    )
    (dst_root / "conversion_stats.json").write_text(
        json.dumps({"source": str(src_root), "stats": stats}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(stats, indent=2))
    print(f"[done] {yaml}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[1] / "dataset_ssdd"))
    ap.add_argument("--dst", default=str(Path(__file__).resolve().parents[1] / "dataset_ssdd_yolo"))
    ap.add_argument("--overwrite", action="store_true")
    convert(ap.parse_args())
