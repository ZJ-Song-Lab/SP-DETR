#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ACM 补强队列汇总（remote/queue_supp.sh 末步）。

对 seeds（默认 13 23 7）逐种子读取：
    mAP:        eval_acm/{base,acm}_main[_s$S]/coco_results_{val,test}{,_nosuppress}.json
    ghost firing: eval_acm/attr_{ssdd,hrs}_{base,acm}[_s$S].json 的 ghost_firing_rate.ALL
    FPPI:        fppi_acm/{full,hrs}_{base,acm}_{inj,clean}[_s$S]/summary.json 的 subsets.all.FPPI
s13 用 queue_acm.sh 的既有无后缀产物，s23/s7 用 _s 后缀产物。

口径与 summarize_acm.py 完全一致（pycocotools COCOeval, score>=0.05）。
输出 supp_summary.md：逐种子表 + 3 种子 mean±std + 每种子 Δ。

用法:
    python remote/supp_summary.py --ws /root/autodl-tmp/rfdetr_ssdd \
        --data /root/autodl-tmp/data/ssdd_roboflow --seeds 13 23 7 --out supp_summary.md
"""
import argparse
import json
import math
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


def ms(vals):
    """mean±std，nan 跳过。"""
    v = [x for x in vals if x == x]  # 过滤 nan
    if not v:
        return "-"
    m = sum(v) / len(v)
    if len(v) < 2:
        return f"{m:.3f}"
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / len(v))
    return f"{m:.3f}±{sd:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default="/root/autodl-tmp/rfdetr_ssdd")
    ap.add_argument("--data", default="/root/autodl-tmp/data/ssdd_roboflow")
    ap.add_argument("--seeds", nargs="+", type=int, default=[13, 23, 7])
    ap.add_argument("--out", default="supp_summary.md")
    a = ap.parse_args()
    ws, data = Path(a.ws), Path(a.data)
    ev, fppi = ws / "eval_acm", ws / "fppi_acm"

    def sfx(s):  # s13 产物无后缀
        return "" if s == 13 else f"_s{s}"

    # ---- 采集 --------------------------------------------------------------
    def mp(kind: str, split: str, sup: bool, s: int) -> float:
        f = ev / f"{kind}_main{sfx(s)}" / f"coco_results_{split}{'_nosuppress' if not sup else ''}.json"
        gt = data / ("valid" if split == "val" else "test") / "_annotations.coco.json"
        if not f.exists():
            return float("nan")
        return map50_95(f, gt)

    def gfr(dataset: str, kind: str, s: int) -> float:
        f = ev / f"attr_{dataset}_{kind}{sfx(s)}.json"
        if not f.exists():
            return float("nan")
        return rj(f)["ghost_firing_rate"]["ALL"]["rate"]

    def fpi(name: str, s: int) -> float:
        f = fppi / f"{name}{sfx(s)}" / "summary.json"
        if not f.exists():
            return float("nan")
        return rj(f)["subsets"]["all"]["FPPI"]

    seeds = a.seeds
    # (行名, 采集函数) — 逐种子列 + 均值列
    metrics = [
        ("mAP50:95 SSDD val, base",            lambda s: mp("base", "val", False, s)),
        ("mAP50:95 SSDD val, acm(nosup)",      lambda s: mp("acm", "val", False, s)),
        ("mAP50:95 SSDD val, acm(PV)",        lambda s: mp("acm", "val", True, s)),
        ("mAP50:95 SSDD test, base",          lambda s: mp("base", "test", False, s)),
        ("mAP50:95 SSDD test, acm(nosup)",    lambda s: mp("acm", "test", False, s)),
        ("mAP50:95 SSDD test, acm(PV)",       lambda s: mp("acm", "test", True, s)),
        ("ΔmAP test (PV − base)",             lambda s: mp("acm", "test", True, s) - mp("base", "test", False, s)),
        ("ghost firing SSDD inj, base",        lambda s: gfr("ssdd", "base", s)),
        ("ghost firing SSDD inj, acm",        lambda s: gfr("ssdd", "acm", s)),
        ("ghost firing HRSID inj, base(零样本)", lambda s: gfr("hrs", "base", s)),
        ("ghost firing HRSID inj, acm(零样本)",  lambda s: gfr("hrs", "acm", s)),
        ("FPPI SSDD inj, base",                lambda s: fpi("full_base_inj", s)),
        ("FPPI SSDD inj, acm(PV)",             lambda s: fpi("full_acm_inj", s)),
        ("FPPI SSDD clean, base",              lambda s: fpi("full_base_clean", s)),
        ("FPPI SSDD clean, acm(PV)",           lambda s: fpi("full_acm_clean", s)),
        ("FPPI HRSID inj, base(零样本)",        lambda s: fpi("hrs_base_inj", s)),
        ("FPPI HRSID inj, acm(PV)(零样本)",     lambda s: fpi("hrs_acm_inj", s)),
        ("FPPI HRSID clean, base(零样本)",      lambda s: fpi("hrs_base_clean", s)),
        ("FPPI HRSID clean, acm(PV)(零样本)",   lambda s: fpi("hrs_acm_clean", s)),
    ]

    # ---- 输出 --------------------------------------------------------------
    hdr = ["指标"] + [f"s{s}" for s in seeds] + ["mean±std"]
    lines = [
        "# ACM 多种子补强结果（s13 来自 queue_acm.sh，s23/s7 来自 queue_supp.sh）", "",
        "口径: COCOeval mAP50:95（score≥0.05）；ghost firing 与 FPPI 均 conf=0.3。",
        "判定（需逐种子成立）: ghost firing 大降 + ΔmAP(test) ≥0 + 干净 FPPI 不升。", "",
        "| " + " | ".join(hdr) + " |",
        "|" + "---|" * len(hdr),
    ]
    for name, fn in metrics:
        vals = []
        for s in seeds:
            try:
                vals.append(fn(s))
            except (FileNotFoundError, KeyError, json.JSONDecodeError):
                vals.append(float("nan"))
        if "ghost firing" in name:
            cells = [f"{v:.1%}" if v == v else "-" for v in vals]
            vv = [x for x in vals if x == x]
            if vv:
                m = sum(vv) / len(vv)
                sd = math.sqrt(sum((x - m) ** 2 for x in vv) / len(vv)) if len(vv) > 1 else 0.0
                avg = f"{m:.1%}±{sd:.1%}"
            else:
                avg = "-"
        else:
            cells = [f"{v:.3f}" if v == v else "-" for v in vals]
            avg = ms(vals)
        lines.append("| " + " | ".join([name] + cells + [avg]) + " |")

    lines.append("")
    text = "\n".join(lines)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[done] 写入 {a.out}")


if __name__ == "__main__":
    main()
