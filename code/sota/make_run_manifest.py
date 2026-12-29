#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Write per-run local SHA256 manifests for SOTA artifacts synchronised from the server."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs" / "sota"
RUNS = ["yolo12s_s13", "yolov13s_s13", "dfine_s_s13", "rtdetr_l_s13_512"]
NOTES = {
    "yolo12s_s13": "YOLOv12s seed13 training/eval artefacts copied from server; best.pt is retained locally and on server.",
    "yolov13s_s13": "YOLOv13s seed13 training/eval artefacts copied from server; last.pt/best.pt remain on server.",
    "dfine_s_s13": "D-FINE-S seed13 training/eval artefacts copied from server; best_stg1.pth/last.pth remain on server.",
    "rtdetr_l_s13_512": "RT-DETR-l imgsz=512 seed13 training/eval artefacts copied from server; best.pt remains on server.",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    for name in RUNS:
        root = ROOT / name
        files = sorted(p for p in root.rglob("*") if p.is_file()
                       and p.name != "server_results_manifest.json")
        entries = [{
            "path": str(p.relative_to(root)).replace("\\", "/"),
            "bytes": p.stat().st_size,
            "sha256": sha256(p),
        } for p in files]
        manifest = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "source_host": "<server-user>@<server-ip> (RTX 3080 Ti 12GB)",
            "remote_root": f"C:/Users/<server-user>/Documents/code/runs/sota/{name}",
            "local_root": str(root),
            "note": NOTES[name],
            "n_files": len(entries),
            "total_bytes": sum(e["bytes"] for e in entries),
            "files": entries,
        }
        out = root / "server_results_manifest.json"
        out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {len(entries)} files, {manifest['total_bytes']} bytes -> {out}")


if __name__ == "__main__":
    main()
