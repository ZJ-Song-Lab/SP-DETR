#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sequential same-protocol baseline training + unified offline evaluation.

Reads a fixed queue so the comparison suite is reproducible:
  yolo11n -> yolov8s -> yolo11s -> yolo26s -> rtdetr-l
Each model trains from COCO pretrained weights on dataset_ssdd_yolo
(train=928, val=232, test=46), epochs=100, patience=25, seed=13, imgsz=640.
The test split is only used by eval_sota.py after training.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
PY = sys.executable
SOTA = CODE / "runs" / "sota"
LOG = SOTA / "queue.log"
STATUS = SOTA / "queue_status.json"

QUEUE = [
    {"name": "yolo11n_s13", "weights": r"weights\sota\yolo11n.pt", "batch": 8, "workers": 2},
    {"name": "yolov8s_s13", "weights": r"weights\sota\yolov8s.pt", "batch": 8, "workers": 2},
    {"name": "yolo11s_s13", "weights": r"weights\sota\yolo11s.pt", "batch": 8, "workers": 2},
    {"name": "yolo26s_s13", "weights": r"weights\sota\yolo26s.pt", "batch": 8, "workers": 2},
    {"name": "rtdetr_l_s13", "weights": r"weights\sota\rtdetr-l.pt", "batch": 4, "workers": 2},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list[str]) -> int:
    log("$ " + " ".join(cmd))
    with LOG.open("a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=str(CODE), stdout=f, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        return p.wait()


def main() -> None:
    SOTA.mkdir(parents=True, exist_ok=True)
    state = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "items": []}
    for item in QUEUE:
        name = item["name"]
        run_dir = SOTA / name
        best = run_dir / "weights" / "best.pt"
        eval_dir = run_dir / "eval"
        summary = eval_dir / "summary.json"
        w = CODE / item["weights"]
        entry = {"name": name, "weights": str(w), "weight_sha256": sha256(w),
                 "batch": item["batch"], "workers": item["workers"]}
        state["items"].append(entry)
        STATUS.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

        if summary.exists():
            log(f"{name}: already evaluated, skip")
            entry["status"] = "skipped_done"
            continue
        if not best.exists():
            if run_dir.exists():
                log(f"{name}: run dir exists without best.pt, refusing to overwrite")
                entry["status"] = "blocked_dir_exists"
                continue
            cmd = [PY, "-u", "sota/run_baseline.py", "--weights", item["weights"],
                   "--name", name, "--epochs", "100", "--patience", "25",
                   "--imgsz", "640", "--batch", str(item["batch"]),
                   "--workers", str(item["workers"]), "--seed", "13"]
            rc = run(cmd)
            entry["train_rc"] = rc
            if rc != 0 or not best.exists():
                log(f"{name}: training failed rc={rc}")
                entry["status"] = "train_failed"
                continue
        else:
            log(f"{name}: best.pt exists, use it")

        entry["best_sha256"] = sha256(best)
        entry["status"] = "trained"
        STATUS.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        rc = run([PY, "-u", "sota/eval_sota.py", "--weights", str(best.relative_to(CODE)),
                  "--name", name, "--out", str(eval_dir.relative_to(CODE)),
                  "--imgsz", "640"])
        entry["eval_rc"] = rc
        entry["status"] = "evaluated" if rc == 0 and summary.exists() else "eval_failed"
        STATUS.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"{name}: {entry['status']}")
    state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    log("queue finished")


if __name__ == "__main__":
    main()
