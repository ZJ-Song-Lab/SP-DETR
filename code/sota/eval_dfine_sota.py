#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified offline evaluation for D-FINE (same protocol as eval_sota.py)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import Resize
from torchvision.transforms.v2.functional import pil_to_tensor
from pycocotools.coco import COCO as RealCOCO
from pycocotools.cocoeval import COCOeval as RealCOCOeval

CODE = Path(__file__).resolve().parents[1]
DFINE_REPO = CODE / "sota" / "dfine_repo"
sys.path.insert(0, str(DFINE_REPO))

from src.core import YAMLConfig  # noqa: E402

GHOST = CODE / "runs" / "ghost_evalset"
SETS = {
    "ssdd_clean": GHOST / "ssdd_clean",
    "ssdd_injected": GHOST / "ssdd_inj",
    "hrsid200_clean": GHOST / "hrs200_clean",
    "hrsid200_injected": GHOST / "hrs200_inj",
    "ssdd_test": CODE / "dataset_ssdd" / "test",
}


def run_tool(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    p = subprocess.run(cmd, cwd=str(CODE), text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}):\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")


def preprocess(path: Path, imgsz: int) -> tuple[torch.Tensor, tuple[int, int]]:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    img = Resize((imgsz, imgsz))(img)
    t = pil_to_tensor(img).float() / 255.0
    return t, (h, w)


@torch.no_grad()
def predict_set(model, postprocessor, img_dir: Path, imgsz: int, conf: float,
                device: str) -> dict[str, list[tuple[float, list[float], int]]]:
    gt = json.loads((img_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    out: dict[str, list] = {}
    for im in gt["images"]:
        p = img_dir / im["file_name"]
        t, (h, w) = preprocess(p, imgsz)
        samples = t.unsqueeze(0).to(device)
        outputs = model(samples)
        orig_sizes = torch.tensor([[w, h]], device=device)
        res = postprocessor(outputs, orig_sizes)[0]
        boxes = res["boxes"].detach().cpu().numpy()
        scores = res["scores"].detach().cpu().numpy()
        labels = res["labels"].detach().cpu().numpy().astype(int)
        recs = []
        for (x1, y1, x2, y2), sc, cl in zip(boxes, scores, labels):
            if sc < conf:
                continue
            x1 = float(np.clip(x1, 0, w))
            y1 = float(np.clip(y1, 0, h))
            x2 = float(np.clip(x2, 0, w))
            y2 = float(np.clip(y2, 0, h))
            if x2 <= x1 or y2 <= y1:
                continue
            recs.append((float(sc), [x1, y1, x2 - x1, y2 - y1], int(cl)))
        out[im["file_name"]] = recs
    return out


def write_coco_results(gt_json: Path, recs_by_name: dict, out_json: Path) -> None:
    coco = json.loads(gt_json.read_text(encoding="utf-8"))
    cat_id = coco["categories"][0]["id"]
    rows = []
    for im in coco["images"]:
        name = im["file_name"]
        for score, bbox, _cls in recs_by_name[name]:
            rows.append({"image_id": im["id"], "category_id": cat_id,
                         "bbox": [round(v, 3) for v in bbox],
                         "score": round(score, 6)})
    out_json.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"  [pred] {out_json.name}: {len(rows)} detections on {len(coco['images'])} images")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf_low", type=float, default=0.001)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else CODE / "runs" / "sota" / args.name / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = YAMLConfig(args.config)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    model = cfg.model
    postprocessor = cfg.postprocessor
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[load] missing={len(missing)} unexpected={len(unexpected)}")
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    params = sum(p.numel() for p in model.parameters())

    preds = {}
    for key in ("ssdd_clean", "ssdd_injected", "hrsid200_clean", "hrsid200_injected"):
        print(f"[{args.name}] predicting {key} ...")
        preds[key] = predict_set(model, postprocessor, SETS[key], args.imgsz,
                                 args.conf_low, device)

    write_coco_results(SETS["ssdd_test"] / "_annotations.coco.json",
                       preds["ssdd_clean"], out_dir / "coco_results_test.json")
    for key, gt_name in (("ssdd_clean", "ssdd_clean"),
                         ("ssdd_injected", "ssdd_injected"),
                         ("hrsid200_clean", "hrsid200_clean"),
                         ("hrsid200_injected", "hrsid200_injected")):
        write_coco_results(SETS[key] / "_annotations.coco.json",
                           preds[key], out_dir / f"coco_results_{gt_name}.json")

    gt = RealCOCO(str(SETS["ssdd_test"] / "_annotations.coco.json"))
    dets = [d for d in json.loads((out_dir / "coco_results_test.json").read_text(encoding="utf-8"))
            if d["score"] >= 0.05]
    ev = RealCOCOeval(gt, gt.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    main_map = {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1]),
                "mAP75": float(ev.stats[2]), "mAR": float(ev.stats[8])}

    fppi = {}
    for key in ("ssdd_clean", "ssdd_injected", "hrsid200_clean", "hrsid200_injected"):
        fo = out_dir / "fppi" / key
        run_tool([sys.executable, "tools/fppi_eval.py",
                  "--gt", str(SETS[key] / "_annotations.coco.json"),
                  "--dt", str(out_dir / f"coco_results_{key}.json"),
                  "--img_dir", str(SETS[key]),
                  "--out", str(fo), "--conf", "0.3", "--iou", "0.5"])
        fppi[key] = json.loads((fo / "summary.json").read_text(encoding="utf-8"))

    attr = {}
    for key in ("ssdd_injected", "hrsid200_injected"):
        clean_tag = "ssdd_clean" if key == "ssdd_injected" else "hrsid200_clean"
        ao = out_dir / "attr" / f"{key}.json"
        ao.parent.mkdir(parents=True, exist_ok=True)
        run_tool([sys.executable, "tools/ghost_attribution.py",
                  "--gt", str(SETS[key] / "_annotations.coco.json"),
                  "--dt", str(out_dir / f"coco_results_{key}.json"),
                  "--dt_clean", str(out_dir / f"coco_results_{clean_tag}.json"),
                  "--arts", str(SETS[key] / "artefacts.json"),
                  "--out", str(ao), "--conf", "0.3", "--gt_iou", "0.5",
                  "--art_iou", "0.3"])
        attr[key] = json.loads(ao.read_text(encoding="utf-8"))

    # latency on SSDD test, batch 1
    imgs = sorted([p for p in SETS["ssdd_test"].iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])[:25]
    for p in imgs[:5]:
        t, _ = preprocess(p, args.imgsz)
        model(t.unsqueeze(0).to(device))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in imgs:
        t, _ = preprocess(p, args.imgsz)
        model(t.unsqueeze(0).to(device))
    torch.cuda.synchronize()
    t_ms = 1000.0 * (time.perf_counter() - t0) / len(imgs)

    def fire(key: str) -> dict:
        g = attr[key]["ghost_firing_rate"]["ALL"]
        return {"rate": g["rate"], "fired": g["fired"], "total": g["total"]}

    summary = {
        "name": args.name,
        "weights": str(args.checkpoint),
        "params": params,
        "params_m": round(params / 1e6, 3),
        "imgsz": args.imgsz,
        "latency_ms_per_image_batch1": round(t_ms, 2),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ssdd_test": main_map,
        "fppi": {k: fppi[k]["subsets"]["all"]["FPPI"] for k in fppi},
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
        "name", "params_m", "imgsz", "latency_ms_per_image_batch1",
        "ssdd_test", "fppi", "firing")}, indent=2, ensure_ascii=False))
    print(f"[done] {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
