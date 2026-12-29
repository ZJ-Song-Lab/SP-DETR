# -*- coding: utf-8 -*-
"""本地用 pycocotools 评估 Atlas 200I DK 板上 acl_infer.py 生成的 COCO results。

前置:
    pip install pycocotools

用法:
    python post_eval.py --dt path/to/coco_results.json
    python post_eval.py --dt results/coco_results.json --gt 其他GT.json

默认 GT 为本地转换好的 SSDD test 标注（code/dataset_ssdd/test/_annotations.coco.json）。
"""
import argparse
import json
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent  # code/
DEFAULT_GT = CODE_DIR / "dataset_ssdd" / "test" / "_annotations.coco.json"


def evaluate(gt_path: str, dt_path: str):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(gt_path)
    dets = json.loads(Path(dt_path).read_text(encoding="utf-8"))
    if not dets:
        raise SystemExit("results 为空（无检测或阈值过高？先试 --conf 0.1 重跑）")

    # 类别 id 对齐检查（SSDD 单类 ship=0）
    gt_cats = set(coco_gt.getCatIds())
    dt_cats = {d["category_id"] for d in dets}
    if not dt_cats.issubset(gt_cats):
        print(f"[warn] results 含 GT 没有的类别: {dt_cats - gt_cats}（GT: {gt_cats}）")

    coco_dt = coco_gt.loadRes(dets)
    e = COCOeval(coco_gt, coco_dt, "bbox")
    e.evaluate()
    e.accumulate()
    e.summarize()

    print("\n===== Atlas 200I DK 端到端检测结果（test 集）=====")
    names = ["AP @[IoU=0.50:0.95]", "AP@IoU=0.50", "AP@IoU=0.75",
             "AP small", "AP medium", "AP large",
             "AR max=1", "AR max=10", "AR max=100",
             "AR small", "AR medium", "AR large"]
    for name, v in zip(names, e.stats):
        print(f"  {name:20s} {v:.4f}")
    print(f"\n  检测总数: {len(dets)}")
    return e.stats[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", required=True, help="板上生成的 coco_results.json")
    ap.add_argument("--gt", default=str(DEFAULT_GT))
    a = ap.parse_args()
    if not Path(a.gt).exists():
        raise SystemExit(f"GT 不存在: {a.gt}（先运行 prepare_dataset.py，或用 --gt 指定）")
    evaluate(a.gt, a.dt)


if __name__ == "__main__":
    main()
