# -*- coding: utf-8 -*-
"""合成鬼影评测集生成（N1 免费 GT；M0-1 人工标注的自动化替代）。

从 SSDD test（46 张，in-domain）与 HRSID test（抽 200 张，cross-domain 近岸多）生成：
    runs/ghost_evalset/<set>_inj/     注入后的图片 + 物理GT的 COCO json + artefacts.json（鬼影GT）
    runs/ghost_evalset/<set>_clean/   同图未注入对照（硬链接）+ 同一份物理GT json

留出参数（与训练注入 InjectConfig 默认值不同，防循环论证）:
    训练默认: az_disp=96, decay=0.45, ghost_prob=0.5, sidelobe_prob=0.3, order=2
    评测留出: az_disp=160, decay=0.55, ghost_prob=0.8, sidelobe_prob=0.4, order=2

用法:
    python tools/make_ghost_evalset.py            # 生成 ssdd46 + hrs200
    python tools/make_ghost_evalset.py --sets ssdd
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))
from sardetr.data.artifact_synth import ArtifactInjector, InjectConfig  # noqa: E402

OUT_ROOT = CODE / "runs" / "ghost_evalset"

# 留出评测配置（区别于训练默认，见模块 docstring）
EVAL_CFG = dict(az_displacement_px=160.0, az_decay=0.55, az_max_order=2,
                ghost_prob=0.8, sidelobe_prob=0.4)


def load_gt(ann_file: Path):
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    boxes_by_img = {}
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        boxes_by_img.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])
    return data, boxes_by_img


def gen_set(name: str, img_dir: Path, ann_file: Path, n_sample: int, seed: int):
    data, boxes_by_img = load_gt(ann_file)
    images = sorted(data["images"], key=lambda im: im["file_name"])
    if n_sample and len(images) > n_sample:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(images), n_sample, replace=False))
        images = [images[i] for i in idx]

    inj_dir = OUT_ROOT / f"{name}_inj"
    clean_dir = OUT_ROOT / f"{name}_clean"
    inj_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    injector = ArtifactInjector(InjectConfig(**EVAL_CFG), seed=seed)
    arts = {"config": EVAL_CFG, "set": name, "images": {}}
    kept_ids = {im["id"] for im in images}
    coco = {"images": images, "annotations": [],
            "categories": [{"id": 0, "name": "ship", "supercategory": "ship"}]}
    aid = 0
    n_art = 0
    for k, im in enumerate(images, 1):
        boxes = np.array(boxes_by_img.get(im["id"], []), dtype=np.float32).reshape(-1, 4)
        img = np.array(Image.open(img_dir / im["file_name"]).convert("RGB"))
        out = injector(img, boxes)
        Image.fromarray(out["image"]).save(inj_dir / im["file_name"], quality=95)
        # clean 对照：同管线重编码（q95）但不注入，消除 JPEG 编码差异混杂
        Image.fromarray(img).save(clean_dir / im["file_name"], quality=95)
        ab = out["artefact_boxes"]
        if len(ab):
            arts["images"][im["file_name"]] = {
                "boxes": [[round(v, 1) for v in b]
                          for b in np.asarray(ab, dtype=float).tolist()],
                "kinds": out["artefact_kinds"], "source": out["artefact_source"]}
            n_art += len(ab)
        for b in boxes.tolist():  # 物理GT原样进 COCO（xywh）
            coco["annotations"].append({"id": aid, "image_id": im["id"], "category_id": 0,
                                        "bbox": [round(b[0], 2), round(b[1], 2),
                                                 round(b[2] - b[0], 2), round(b[3] - b[1], 2)],
                                        "area": round((b[2] - b[0]) * (b[3] - b[1]), 2),
                                        "iscrowd": 0})
            aid += 1
        if k % 50 == 0 or k == len(images):
            print(f"  [{name}] {k}/{len(images)}，伪影累计 {n_art}")

    for d in (inj_dir, clean_dir):
        (d / "_annotations.coco.json").write_text(json.dumps(coco, ensure_ascii=False),
                                                  encoding="utf-8")
    (inj_dir / "artefacts.json").write_text(json.dumps(arts, ensure_ascii=False),
                                            encoding="utf-8")
    n_with = len(arts["images"])
    print(f"[{name}] 完成: {len(images)} 图（{n_with} 图含伪影，共 {n_art} 个伪影）"
          f" -> {inj_dir.name} / {clean_dir.name}")
    return {"set": name, "n_images": len(images), "n_img_with_art": n_with, "n_artefacts": n_art}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["ssdd", "hrs"], choices=["ssdd", "hrs"])
    ap.add_argument("--hrs_n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    jobs = {"ssdd": (CODE / "dataset_ssdd" / "test", None),
            "hrs": (CODE / "dataset_hrsid" / "test", a.hrs_n)}
    stats = []
    for s in a.sets:
        img_dir, n = jobs[s]
        ann = img_dir / "_annotations.coco.json"
        stats.append(gen_set(f"{s}{n or ''}", img_dir, ann, n, a.seed))
    summary_path = OUT_ROOT / "summary.json"
    summary_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
