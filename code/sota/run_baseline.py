#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train one same-protocol SOTA detector baseline with Ultralytics.

Protocol (shared by every baseline in the comparison table):
  - data: the paper's fixed SSDD split (train=928, val=232, test=46)
  - pretrained COCO weights, fine-tuned on SSDD only
  - epochs=100, patience=25, seed=13, imgsz=640 (official default)
  - official Ultralytics optimizer/augmentation defaults (optimizer='auto')
  - batch size chosen per model to fit the available GPU; recorded in args.yaml
The test split is never used for model selection (val drives best.pt).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="pretrained .pt path or Ultralytics name")
    ap.add_argument("--name", required=True, help="run name under runs/sota")
    ap.add_argument("--data", default=str(root / "dataset_ssdd_yolo" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default="0")
    ap.add_argument("--cache", default="false", help="true/false/ram/disk")
    ap.add_argument("--project", default=str(root / "runs" / "sota"))
    ap.add_argument("--exist_ok", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.weights)
    info = {
        "name": args.name,
        "weights": str(args.weights),
        "params": int(sum(p.numel() for p in model.model.parameters())),
        "protocol": {
            "epochs": args.epochs, "patience": args.patience, "imgsz": args.imgsz,
            "batch": args.batch, "seed": args.seed, "data": args.data,
            "optimizer": "auto (Ultralytics official defaults)",
        },
    }
    out_dir = Path(args.project) / args.name
    if out_dir.exists() and not args.exist_ok:
        raise SystemExit(f"output directory already exists: {out_dir}")
    model.train(
        data=args.data,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=args.cache.lower() in ("1", "true", "yes"),
        seed=args.seed,
        deterministic=True,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        amp=not args.no_amp,
        pretrained=True,
        optimizer="auto",
        plots=False,
        verbose=True,
    )
    save_dir = Path(model.trainer.save_dir)
    (save_dir / "run_config.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {save_dir}")


if __name__ == "__main__":
    main()
