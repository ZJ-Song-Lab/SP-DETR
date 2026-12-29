#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACM 全量流水线汇总（remote/queue_acm.sh 末步）。

读 $WS/eval_acm/（eval_acm.py 双版本推理 + ghost_attribution 归因）与
$WS/fppi_acm/（fppi_eval.py）产物，拼 base vs ACM 对比表写 acm_summary.md 并打印。

列口径（与本地 runs/mini_acm/summary.md 一致）:
    base = nano_s13 ckpt 的 nosuppress 输出（纯基线部署行为）
    acm(nosup) = ACM ckpt 未抑制输出（PV 头只学匹配，不干预得分）
    acm(PV抑制) = ACM ckpt 抑制输出（score x (1-p_artefact)，部署形态）

HRSID 部分为 SSDD 训练 -> HRSID 鬼影集零样本泛化（queue_acm.sh WITH_HRS=1 时才有产物）。

用法:
    python remote/summarize_acm.py --ws /root/autodl-tmp/rfdetr_ssdd \
        --data /root/autodl-tmp/data/ssdd_roboflow --out acm_summary.md
"""
import argparse
import json
from pathlib import Path


def rj(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def map50_95(res_json: Path, gt_json: Path) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(str(gt_json))
    dt = [d for d in rj(res_json) if d["score"] >= 0.05]
    if not dt:
        return float("nan")
    ev = COCOeval(gt, gt.loadRes(dt), "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[0])


def frate(ws: Path, name: str) -> str:
    """伪影开火率 ALL / 一阶鬼影 o1 / 旁瓣 sl（conf=0.3，IoU 口径见 ghost_attribution）。"""
    g = rj(ws / "eval_acm" / f"{name}.json")["ghost_firing_rate"]
    d, o1, sl = g["ALL"], g.get("ghost_o1", {}), g.get("sidelobe", {})
    return (f"{d['rate']:.1%} ({d['fired']}/{d['total']})"
            f" | o1 {o1.get('rate', 0):.1%} | sl {sl.get('rate', 0):.1%}")


def nfp(ws: Path, name: str) -> str:
    d = rj(ws / "eval_acm" / f"{name}.json")
    return f"{d['n_new_fp']} ({d['new_fp_attributed_frac']:.0%} 归因)"


def fpi(ws: Path, name: str) -> str:
    return f"{rj(ws / 'fppi_acm' / name / 'summary.json')['subsets']['all']['FPPI']:.3f}"


def fmt(fn, *args) -> str:
    """产物在才执行，否则 '-'（HRSID 未跑 / 部分组失败时不炸汇总）。"""
    try:
        return fn(*args)
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default="/root/autodl-tmp/rfdetr_ssdd")
    ap.add_argument("--data", default="/root/autodl-tmp/data/ssdd_roboflow")
    ap.add_argument("--out", default="acm_summary.md")
    a = ap.parse_args()
    ws, data = Path(a.ws), Path(a.data)
    ev = ws / "eval_acm"

    # ---- mAP50:95（正式指标，SSDD val/test 全量）----
    def mp(group: str, split: str, sup: bool) -> str:
        f = ev / f"{group}_main" / f"coco_results_{split}{'_nosuppress' if not sup else ''}.json"
        gt = data / ("valid" if split == "val" else "test") / "_annotations.coco.json"
        if not f.exists():
            return "-"
        return f"{map50_95(f, gt):.3f}"

    rows = [
        ("mAP50:95 SSDD valid", mp("base", "val", False), mp("acm", "val", False), mp("acm", "val", True)),
        ("mAP50:95 SSDD test",  mp("base", "test", False), mp("acm", "test", False), mp("acm", "test", True)),
        ("ghost firing SSDD inj", fmt(frate, ws, "attr_ssdd_base"), "-", fmt(frate, ws, "attr_ssdd_acm")),
        ("ghost firing HRSID inj (零样本)", fmt(frate, ws, "attr_hrs_base"), "-", fmt(frate, ws, "attr_hrs_acm")),
        ("FPPI SSDD inj (conf .3)", fmt(fpi, ws, "full_base_inj"),
         fmt(fpi, ws, "full_acm_inj_nosup"), fmt(fpi, ws, "full_acm_inj")),
        ("FPPI SSDD clean", fmt(fpi, ws, "full_base_clean"),
         fmt(fpi, ws, "full_acm_clean_nosup"), fmt(fpi, ws, "full_acm_clean")),
        ("FPPI HRSID inj (零样本)", fmt(fpi, ws, "hrs_base_inj"),
         fmt(fpi, ws, "hrs_acm_inj_nosup"), fmt(fpi, ws, "hrs_acm_inj")),
        ("FPPI HRSID clean (零样本)", fmt(fpi, ws, "hrs_base_clean"),
         fmt(fpi, ws, "hrs_acm_clean_nosup"), fmt(fpi, ws, "hrs_acm_clean")),
        ("新发FP SSDD inj", fmt(nfp, ws, "attr_ssdd_base"), "-", fmt(nfp, ws, "attr_ssdd_acm")),
        ("新发FP HRSID inj (零样本)", fmt(nfp, ws, "attr_hrs_base"), "-", fmt(nfp, ws, "attr_hrs_acm")),
    ]

    lines = [
        "# ACM 全量结果（N1 主实验）", "",
        "配置: RFDETRNano@512, SSDD 全量, M1 配方（有效批16/100ep/patience25）；",
        "ACM(注入p=0.5, 联合匹配[物理GT|伪影列], PV头 λ2=1.0) vs nano_s13 同种子对照。",
        "判定: ghost firing 显著降 + mAP 不塌 + FPPI(干净) 不升。", "",
        "| 指标 | base(nano_s13) | acm(nosup) | acm(PV抑制) |",
        "|---|---|---|---|",
    ]
    lines += [f"| {n} | {b} | {c} | {d} |" for n, b, c, d in rows]
    lines.append("")
    text = "\n".join(lines)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[done] 写入 {a.out}")


if __name__ == "__main__":
    main()
