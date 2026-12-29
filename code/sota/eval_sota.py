#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified offline evaluation for Ultralytics SOTA baselines.

Mirrors the paper's evaluation protocol exactly:
  - SSDD test mAP50:95: COCOeval, detections filtered at score >= 0.05,
    maxDets=100 (same as the main paper numbers).
  - FPPI: tools/fppi_eval.py at conf=0.30, IoU=0.5, same land cache.
  - Ghost firing: tools/ghost_attribution.py at conf=0.30, art IoU=0.3,
    physical GT IoU=0.5, same SSDD-injected / HRSID-injected sets.
Predictions are written as COCO result JSONs keyed by each GT's file_name,
so the baselines see exactly the same images and GT files as the host model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

CODE = Path(__file__).resolve().parents[1]
GHOST = CODE / "runs" / "ghost_evalset"
SETS = {
    "ssdd_clean": GHOST / "ssdd_clean",
    "ssdd_injected": GHOST / "ssdd_inj",
    "hrsid200_clean": GHOST / "hrs200_clean",
    "hrsid200_injected": GHOST / "hrs200_inj",
}


def predict_records(model: YOLO, img_dir: Path, imgsz: int, conf: float,
                    device: str) -> dict[str, list[tuple[float, list[float], int]]]:
    """file_name -> [(score, [x, y, w, h] in pixels, cls_id), ...]."""
    out: dict[str, list] = {}
    results = model.predict(
        source=str(img_dir), stream=True, conf=conf, iou=0.7, max_det=300,
        imgsz=imgsz, device=device, verbose=False, save=False,
    )
    for r in results:
        name = Path(r.path).name
        recs = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.detach().cpu().numpy()
            confs = r.boxes.conf.detach().cpu().numpy()
            clss = r.boxes.cls.detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), sc, cl in zip(xyxy, confs, clss):
                recs.append((float(sc), [float(x1), float(y1),
                                         float(x2 - x1), float(y2 - y1)], int(cl)))
        out[name] = recs
    return out


def write_coco_results(gt_json: Path, recs_by_name: dict, out_json: Path) -> None:
    coco = json.loads(gt_json.read_text(encoding="utf-8"))
    cat_id = coco["categories"][0]["id"]
    rows = []
    missing = []
    for im in coco["images"]:
        name = im["file_name"]
        if name not in recs_by_name:
            missing.append(name)
            continue
        for score, bbox, _cls in recs_by_name[name]:
            rows.append({"image_id": im["id"], "category_id": cat_id,
                         "bbox": [round(v, 3) for v in bbox],
                         "score": round(score, 6)})
    if missing:
        raise RuntimeError(f"Missing predictions for {len(missing)} images: {missing[:3]}")
    out_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"  [pred] {out_json.name}: {len(rows)} detections on {len(coco['images'])} images")


def coco_metrics(gt_json: Path, dt_json: Path) -> dict:
    gt = COCO(str(gt_json))
    dets = [d for d in json.loads(dt_json.read_text(encoding="utf-8"))
            if d["score"] >= 0.05]
    if not dets:
        return {"mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "mAR": 0.0}
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1]),
            "mAP75": float(ev.stats[2]), "mAR": float(ev.stats[8])}


def run_tool(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    p = subprocess.run(cmd, cwd=str(CODE), text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}):\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")


def latency_ms(model: YOLO, img_dir: Path, imgsz: int, device: str,
                n_warm: int = 5, n_run: int = 20) -> float:
    imgs = sorted([p for p in img_dir.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    sample = imgs[:max(n_warm + n_run, 1)]
    for p in sample[:n_warm]:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False, save=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in sample:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False, save=False)
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / len(sample)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf_low", type=float, default=0.001)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    weights = Path(args.weights)
    out_dir = Path(args.out) if args.out else CODE / "runs" / "sota" / args.name / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    params = int(sum(p.numel() for p in model.model.parameters()))
    weight_mb = weights.stat().st_size / (1024 * 1024)

    preds = {}
    for key, d in SETS.items():
        print(f"[{args.name}] predicting {key} ...")
        preds[key] = predict_records(model, d, args.imgsz, args.conf_low, args.device)

    # COCO result JSONs against each GT file
    write_coco_results(CODE / "dataset_ssdd" / "test" / "_annotations.coco.json",
                       preds["ssdd_clean"], out_dir / "coco_results_test.json")
    for key, gt_name in (("ssdd_clean", "ssdd_clean"),
                         ("ssdd_injected", "ssdd_injected"),
                         ("hrsid200_clean", "hrsid200_clean"),
                         ("hrsid200_injected", "hrsid200_injected")):
        write_coco_results(SETS[key] / "_annotations.coco.json",
                           preds[key], out_dir / f"coco_results_{gt_name}.json")

    # mAP on the paper's official SSDD test GT
    main_map = coco_metrics(CODE / "dataset_ssdd" / "test" / "_annotations.coco.json",
                            out_dir / "coco_results_test.json")

    # FPPI on all four sets (same tool / cache as the paper)
    fppi_keys = {
        "ssdd_clean": "ssdd_clean",
        "ssdd_injected": "ssdd_injected",
        "hrsid200_clean": "hrsid200_clean",
        "hrsid200_injected": "hrsid200_injected",
    }
    fppi = {}
    for key, tag in fppi_keys.items():
        fo = out_dir / "fppi" / key
        run_tool([sys.executable, "tools/fppi_eval.py",
                  "--gt", str(SETS[key] / "_annotations.coco.json"),
                  "--dt", str(out_dir / f"coco_results_{tag}.json"),
                  "--img_dir", str(SETS[key]),
                  "--out", str(fo), "--conf", "0.3", "--iou", "0.5"])
        fppi[key] = json.loads((fo / "summary.json").read_text(encoding="utf-8"))

    # Ghost attribution on the two injected sets
    attr = {}
    for key, tag in (("ssdd_injected", "ssdd_injected"),
                     ("hrsid200_injected", "hrsid200_injected")):
        clean_tag = "ssdd_clean" if key == "ssdd_injected" else "hrsid200_clean"
        ao = out_dir / "attr" / f"{key}.json"
        ao.parent.mkdir(parents=True, exist_ok=True)
        run_tool([sys.executable, "tools/ghost_attribution.py",
                  "--gt", str(SETS[key] / "_annotations.coco.json"),
                  "--dt", str(out_dir / f"coco_results_{tag}.json"),
                  "--dt_clean", str(out_dir / f"coco_results_{clean_tag}.json"),
                  "--arts", str(SETS[key] / "artefacts.json"),
                  "--out", str(ao), "--conf", "0.3", "--gt_iou", "0.5",
                  "--art_iou", "0.3"])
        attr[key] = json.loads(ao.read_text(encoding="utf-8"))

    t_ms = latency_ms(model, SETS["ssdd_clean"], args.imgsz, args.device)

    def fire(key: str) -> dict:
        g = attr[key]["ghost_firing_rate"]["ALL"]
        return {"rate": g["rate"], "fired": g["fired"], "total": g["total"]}

    summary = {
        "name": args.name,
        "weights": str(weights),
        "params": params,
        "params_m": round(params / 1e6, 3),
        "weight_mb": round(weight_mb, 2),
        "imgsz": args.imgsz,
        "latency_ms_per_image_batch1": round(t_ms, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ssdd_test": main_map,
        "fppi": {
            "ssdd_clean": fppi["ssdd_clean"]["subsets"]["all"]["FPPI"],
            "ssdd_injected": fppi["ssdd_injected"]["subsets"]["all"]["FPPI"],
            "hrsid200_clean": fppi["hrsid200_clean"]["subsets"]["all"]["FPPI"],
            "hrsid200_injected": fppi["hrsid200_injected"]["subsets"]["all"]["FPPI"],
        },
        "firing": {
            "ssdd_injected": fire("ssdd_injected"),
            "hrsid200_injected": fire("hrsid200_injected"),
        },
        "fppi_detail": fppi,
        "attr_detail": attr,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in (
        "name", "params_m", "weight_mb", "imgsz", "latency_ms_per_image_batch1",
        "ssdd_test", "fppi", "firing")}, indent=2, ensure_ascii=False))
    print(f"[done] {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
