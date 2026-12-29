#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACM 训练侧内部消融汇总（remote/queue_ablation.sh 末步）。

行（全部 seed=13）:
    base      : eval_acm/base_main, attr_ssdd_base, fppi full_base_*        (queue_acm.sh 产物)
    acm(完整) : eval_acm/acm_main,  attr_ssdd_acm,  fppi full_acm_*         (queue_acm.sh 产物)
    injonly   : 注入无辅助列（伪影当背景负样本）
    nopv      : 联合匹配但 λ2=0（无 PV 监督）
    lam05/lam20: λ_art ∈ {0.5, 2.0}

产物命名（queue_ablation.sh）:
    mAP:        eval_acm/abl_{cfg}_main/coco_results_test{,_nosuppress}.json
    ghost firing: eval_acm/attr_abl_{cfg}_{nosup,sup}.json
    FPPI:        fppi_acm/abl_{cfg}_{inj,clean}_{nosup,sup}/summary.json

口径: COCOeval mAP50:95（score≥0.05）；firing 与 FPPI 均 conf=0.3。
输出两张表: 未抑制口径（训练侧效应，跨全部行可比）+ PV 抑制口径（有监督 PV 头的行）。

用法:
    python remote/ablation_summary.py --ws /root/autodl-tmp/rfdetr_ssdd \
        --data /root/autodl-tmp/data/ssdd_roboflow --out ablation_summary.md
"""
import argparse
import json
from pathlib import Path


def rj(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def map50_95(res_json: Path, gt_json: Path):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(str(gt_json))
    dt = [d for d in rj(res_json) if d["score"] >= 0.05]
    if not dt:
        return None
    ev = COCOeval(gt, gt.loadRes(dt), "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[0])


def fmt(v, pct=False, nd=3):
    if v is None:
        return "-"
    return f"{v:.1%}" if pct else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default="/root/autodl-tmp/rfdetr_ssdd")
    ap.add_argument("--data", default="/root/autodl-tmp/data/ssdd_roboflow")
    ap.add_argument("--out", default="ablation_summary.md")
    a = ap.parse_args()
    ws, data = Path(a.ws), Path(a.data)
    ev, fppi = ws / "eval_acm", ws / "fppi_acm"
    gt_test = data / "test" / "_annotations.coco.json"

    def map_main(prefix, sup):
        f = ev / f"{prefix}_main" / f"coco_results_test{'_nosuppress' if not sup else ''}.json"
        return map50_95(f, gt_test) if f.exists() else None

    def firing(attr_name):
        f = ev / f"{attr_name}.json"
        return rj(f)["ghost_firing_rate"]["ALL"]["rate"] if f.exists() else None

    def fp(name):
        f = fppi / name / "summary.json"
        return rj(f)["subsets"]["all"]["FPPI"] if f.exists() else None

    # (行名, 描述, main前缀, attr前缀, fppi前缀)
    rows = [
        ("base (R0)",   "无注入、基线匹配",           "base", "attr_ssdd_base", "full_base"),
        ("acm (完整)",  "注入+联合匹配+PV (λ=1,λ2=1)", "acm",  "attr_ssdd_acm",  "full_acm"),
        ("injonly",     "注入、无辅助列（伪影当背景）",  "abl_injonly", "attr_abl_injonly", "abl_injonly"),
        ("nopv",        "注入+联合匹配、λ2=0",          "abl_nopv",    "attr_abl_nopv",    "abl_nopv"),
        ("lam05",       "注入+联合匹配+PV、λ=0.5",      "abl_lam05",   "attr_abl_lam05",   "abl_lam05"),
        ("lam20",       "注入+联合匹配+PV、λ=2.0",      "abl_lam20",   "attr_abl_lam20",   "abl_lam20"),
    ]

    lines = [
        "# ACM 训练侧内部消融（seed=13，SSDD）", "",
        "口径: COCOeval mAP50:95（score≥0.05）；ghost firing 与 FPPI 均 conf=0.3。",
        "表 A 未抑制口径（coco_results_*_nosuppress）: 隔离训练侧效应，全行可比；",
        "表 B PV 抑制口径（score×(1-p_art)，仅 PV 头受监督的行；base 用 nosuppress 同列）。", "",
        "## 表 A 未抑制口径（训练侧效应）", "",
        "| 配置 | 说明 | test mAP | 鬼影开火率(inj) | FPPI(inj) | FPPI(clean) |",
        "|---|---|---|---|---|---|",
    ]
    for name, desc, mp, at, fp_ in rows:
        # base 行：nosuppress 版；其余消融行：abl_{cfg}_nosup
        if at.startswith("attr_abl_"):
            fr = firing(at + "_nosup")
            fi = fp(fp_ + "_inj_nosup")
            fc = fp(fp_ + "_clean_nosup")
        else:
            fr = firing(at)
            fi = fp(fp_ + "_inj")
            fc = fp(fp_ + "_clean")
        lines.append(f"| {name} | {desc} | {fmt(map_main(mp, sup=False))} "
                     f"| {fmt(fr, pct=True)} | {fmt(fi)} | {fmt(fc)} |")

    lines += ["", "## 表 B PV 抑制口径（推理含 PV 乘子）", "",
              "| 配置 | test mAP | 鬼影开火率(inj) | FPPI(inj) | FPPI(clean) |",
              "|---|---|---|---|---|"]
    for name, desc, mp, at, fp_ in rows:
        if at.startswith("attr_abl_lam"):
            lines.append(f"| {name} | {fmt(map_main(mp, sup=True))} "
                         f"| {fmt(firing(at + '_sup'), pct=True)} "
                         f"| {fmt(fp(fp_ + '_inj_sup'))} | {fmt(fp(fp_ + '_clean_sup'))} |")
        elif mp in ("base", "acm"):
            # 既有参照：acm 用 sup 版；base 无 PV 头，nosuppress 即其推理版
            lines.append(f"| {name} | {fmt(map_main(mp, sup=(mp == 'acm')))} "
                         f"| {fmt(firing(at), pct=True)} "
                         f"| {fmt(fp(fp_ + '_inj'))} | {fmt(fp(fp_ + '_clean'))} |")
        else:
            lines.append(f"| {name} | -（PV 头未监督，不适用） | - | - | - |")

    lines.append("")
    text = "\n".join(lines)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[done] 写入 {a.out}")


if __name__ == "__main__":
    main()
