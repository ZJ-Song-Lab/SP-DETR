#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-flight check for the same-protocol SOTA comparison.

Verifies dataset splits, label conversion, shared evaluation sets and baseline
weights, then writes runs/sota/protocol.json with hashes and the fixed queue.
No GPU training is started here.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import ultralytics
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
SOTA = CODE / "runs" / "sota"
DS = CODE / "dataset_ssdd"
DS_YOLO = CODE / "dataset_ssdd_yolo"
EVAL = CODE / "runs" / "ghost_evalset"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_split(name: str, expected_imgs: int, expected_boxes: int) -> dict:
    gt_path = DS / name / "_annotations.coco.json"
    coco = json.loads(gt_path.read_text(encoding="utf-8"))
    n_img = len(coco["images"])
    n_box = len(coco["annotations"])
    assert n_img == expected_imgs, (name, n_img, expected_imgs)
    assert n_box == expected_boxes, (name, n_box, expected_boxes)
    assert len(coco["categories"]) == 1
    cat = coco["categories"][0]
    # Image files exist and dimensions match COCO metadata.
    for im in coco["images"]:
        p = DS / name / im["file_name"]
        assert p.exists(), f"missing image {p}"
        with Image.open(p) as pil:
            assert pil.size == (im["width"], im["height"]), (p, pil.size)
    # YOLO conversion files exist and have at least the same number of boxes.
    yolo_img = DS_YOLO / "images" / ("val" if name == "valid" else name)
    yolo_lbl = DS_YOLO / "labels" / ("val" if name == "valid" else name)
    n_yolo_imgs = len(list(yolo_img.glob("*.*")))
    n_yolo_boxes = 0
    for im in coco["images"]:
        lp = yolo_lbl / (Path(im["file_name"]).stem + ".txt")
        assert lp.exists(), f"missing label {lp}"
        n_yolo_boxes += len([l for l in lp.read_text().splitlines() if l.strip()])
    assert n_yolo_imgs == expected_imgs, (name, n_yolo_imgs)
    assert n_yolo_boxes == expected_boxes, (name, n_yolo_boxes, expected_boxes)
    return {"images": n_img, "boxes": n_box, "category": cat,
            "gt": str(gt_path.relative_to(CODE)), "gt_sha256": sha256(gt_path)}


def check_eval_set(name: str, expected_imgs: int, has_artefacts: bool) -> dict:
    d = EVAL / name
    gt_path = d / "_annotations.coco.json"
    coco = json.loads(gt_path.read_text(encoding="utf-8"))
    assert len(coco["images"]) == expected_imgs, (name, len(coco["images"]))
    for im in coco["images"]:
        im["_exists"] = (d / im["file_name"]).exists()
    assert all(im["_exists"] for im in coco["images"]), f"missing image in {name}"
    out = {"images": len(coco["images"]), "boxes": len(coco["annotations"]),
           "gt": str(gt_path.relative_to(CODE)), "gt_sha256": sha256(gt_path)}
    if has_artefacts:
        ap = d / "artefacts.json"
        arts = json.loads(ap.read_text(encoding="utf-8"))
        out["artefact_images"] = len(arts.get("images", {}))
        out["artefacts_sha256"] = sha256(ap)
    return out


def main() -> None:
    checks = {
        "splits": {
            "train": check_split("train", 928, 2041),
            "valid": check_split("valid", 232, 546),
            "test": check_split("test", 46, 172),
        },
        "eval_sets": {
            "ssdd_clean": check_eval_set("ssdd_clean", 46, False),
            "ssdd_inj": check_eval_set("ssdd_inj", 46, True),
            "hrs200_clean": check_eval_set("hrs200_clean", 200, False),
            "hrs200_inj": check_eval_set("hrs200_inj", 200, True),
        },
    }
    weights = [
        ("yolo11n_s13", "YOLO11n", "weights/sota/yolo11n.pt", 8),
        ("yolov8s_s13", "YOLOv8s", "weights/sota/yolov8s.pt", 8),
        ("yolo11s_s13", "YOLO11s", "weights/sota/yolo11s.pt", 8),
        ("yolo26s_s13", "YOLO26s", "weights/sota/yolo26s.pt", 8),
        ("rtdetr_l_s13", "RT-DETR-l", "weights/sota/rtdetr-l.pt", 4),
    ]
    model_checks = []
    for run, label, rel, batch in weights:
        w = CODE / rel
        assert w.exists() and w.stat().st_size > 1e6, f"bad weight {w}"
        model_checks.append({"run": run, "label": label, "weights": rel,
                             "weights_sha256": sha256(w),
                             "size_mb": round(w.stat().st_size / (1024 * 1024), 2),
                             "batch": batch, "workers": 2})
    eval_manifest = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if torch.cuda.is_available() else None,
        "disk_free_gb": round(shutil.disk_usage(ROOT).free / 1e9, 2),
        "train_cfg": {
            "data": "dataset_ssdd_yolo/data.yaml",
            "data_sha256": sha256(DS_YOLO / "data.yaml"),
            "epochs": 100, "patience": 25, "seed": 13, "imgsz": 640,
            "optimizer": "auto", "pretrained": "COCO", "amp": True,
            "deterministic": True, "selection": "val best.pt",
            "model_selection_test_usage": "none",
        },
        "eval_cfg": {
            "map": "COCOeval bbox, score>=0.05, maxDets=100, official test GT",
            "fppi": "conf=0.3, IoU=0.5, same land cache (land_cache_v2.json)",
            "firing": "conf=0.3, art IoU=0.3, physical GT IoU<0.5",
            "pred_conf_low": 0.001, "pred_iou": 0.7, "pred_max_det": 300,
        },
        "checks": checks,
        "models": model_checks,
        "queue_script": "sota/run_queue.py",
        "eval_script": "sota/eval_sota.py",
        "compile_script": "sota/compile_sota.py",
    }
    SOTA.mkdir(parents=True, exist_ok=True)
    out = SOTA / "protocol.json"
    out.write_text(json.dumps(eval_manifest, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"[ok] preflight passed; wrote {out}")
    print(json.dumps({"splits": {k: v["images"] for k, v in checks["splits"].items()},
                      "eval_sets": checks["eval_sets"],
                      "models": [(m["label"], m["size_mb"], m["batch"])
                                 for m in model_checks]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
