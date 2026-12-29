#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本机消融汇总（eval_ablation_local.ps1 产物 + remote_artifacts 参照行）。

行（全部 seed=13，SSDD test）:
    base   : remote_artifacts/eval_acm/base_main, attr_ssdd_base, fppi full_base_*   （远程参照）
    acm    : remote_artifacts/eval_acm/acm_main,  attr_ssdd_acm,  fppi full_acm_*    （远程参照）
    injonly/nopv : runs/eval_acm/abl_{cfg}_*, attr_abl_{cfg}_nosup, fppi abl_{cfg}_*_nosup（本机）

口径与 remote/ablation_summary.py 一致: COCOeval mAP50:95（score>=0.05, conf 阈 0.05）;
ghost firing 与 FPPI 均 conf=0.3。
injonly/nopv 的 PV 头未受监督，只列未抑制口径。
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
    ap.add_argument("--root", default=r"D:\3-dinghuibianyuan\code")
    ap.add_argument("--out", default=r"D:\3-dinghuibianyuan\code\runs\ablation_summary_local.md")
    a = ap.parse_args()
    root = Path(a.root)
    runs_ev, runs_fppi = root / "runs" / "eval_acm", root / "runs" / "fppi_acm"
    ref_ev, ref_fppi = root / "remote_artifacts" / "eval_acm", root / "remote_artifacts" / "fppi_acm"
    gt_test = root / "dataset_ssdd" / "test" / "_annotations.coco.json"

    def firing(ev_dir, attr_name):
        f = ev_dir / f"{attr_name}.json"
        return rj(f)["ghost_firing_rate"]["ALL"]["rate"] if f.exists() else None

    def fp(fppi_dir, name):
        f = fppi_dir / name / "summary.json"
        return rj(f)["subsets"]["all"]["FPPI"] if f.exists() else None

    # (行名, 说明, mAP文件, gt, attr名/目录, fppi前缀/目录, attr后缀, fppi后缀)
    rows = [
        ("base (R0)", "无注入、基线匹配", ref_ev / "base_main" / "coco_results_test_nosuppress.json",
         ref_ev, ref_fppi, "attr_ssdd_base", "full_base", "", ""),
        ("acm (完整)", "注入+联合匹配+PV", ref_ev / "acm_main" / "coco_results_test.json",
         ref_ev, ref_fppi, "attr_ssdd_acm", "full_acm", "", ""),
        ("injonly", "注入、无辅助列（伪影当背景）", runs_ev / "abl_injonly_main" / "coco_results_test_nosuppress.json",
         runs_ev, runs_fppi, "attr_abl_injonly", "abl_injonly", "_nosup", "_nosup"),
        ("nopv", "注入+联合匹配、λ2=0", runs_ev / "abl_nopv_main" / "coco_results_test_nosuppress.json",
         runs_ev, runs_fppi, "attr_abl_nopv", "abl_nopv", "_nosup", "_nosup"),
    ]

    lines = [
        "# ACM 训练侧内部消融（seed=13，SSDD test，本机 2 组 + 远程参照）", "",
        "口径: COCOeval mAP50:95（score≥0.05）；ghost firing 与 FPPI 均 conf=0.3。",
        "injonly/nopv 为未抑制口径（PV 头未受监督）；acm 行为其真实推理（含 PV 乘子）；base 无 PV 头。", "",
        "| 配置 | 说明 | test mAP50:95 | 鬼影开火率(inj) | FPPI(inj) | FPPI(clean) |",
        "|---|---|---|---|---|---|",
    ]
    for name, desc, mj, ev_dir, fppi_dir, at, fp_, at_sfx, fp_sfx in rows:
        m = map50_95(mj, gt_test) if mj.exists() else None
        fr = firing(ev_dir, at + at_sfx)
        fi = fp(fppi_dir, fp_ + "_inj" + fp_sfx)
        fc = fp(fppi_dir, fp_ + "_clean" + fp_sfx)
        lines.append(f"| {name} | {desc} | {fmt(m)} | {fmt(fr, pct=True)} | {fmt(fi)} | {fmt(fc)} |")

    lines.append("")
    text = "\n".join(lines)
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[done] 写入 {a.out}")


if __name__ == "__main__":
    main()
