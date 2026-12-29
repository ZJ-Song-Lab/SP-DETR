# -*- coding: utf-8 -*-
"""ACM 本机迷你预验证流水线（RTX 3050，约 2-3h）——全量训练前的风险消除。

目的: 在租实例前回答"PV 头能否学出区分度、ACM 能否降 ghost firing 而不掉 AP"。
设计: 同种子(mini 对照)两组训练 —— mini_base(--no-acm) vs mini_acm(--acm)，
      SSDD train 400 图子集、384 分辨率（4GB 显存）、有效批 8、15 epoch、无多尺度；
      评估三布局: mini test(=SSDD test 46 图, 物理GT mAP) / rf_inj(注入图) / rf_clean；
      对比: ghost firing rate、FPPI(clean/inj)、新发FP归因、mAP50:95。

全部步骤幂等（产物存在即跳过），中断重跑自动续训 last.ckpt。
产物: runs/mini_acm/summary.md + 各步 json。
"""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
PY = sys.executable
MINI = CODE / "dataset_ssdd_mini"
SRC = CODE / "dataset_ssdd"
GHOST = CODE / "runs" / "ghost_evalset"
OUT = CODE / "runs" / "mini_acm"
FPPI_V2 = CODE / "runs" / "fppi_v2"
EPOCHS, RES, BS, ACCUM = 15, 384, 2, 4
N_TRAIN, N_VALID, SEED = 400, 80, 13

CFG_NOTE = (f"mini: SSDD train{N_TRAIN}/valid{N_VALID} 子集, nano@{RES}, 有效批{BS*ACCUM}, "
            f"{EPOCHS}ep, 无多尺度, seed={SEED}")


def sh(cmd: list, log: str) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    logf = Path(log)
    logf.parent.mkdir(parents=True, exist_ok=True)
    with open(logf, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(str(c) for c in cmd)}\n")
        r = subprocess.run([str(c) for c in cmd], cwd=CODE, stdout=f,
                           stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"[fail] rc={r.returncode}，日志: {logf}")


def link_tree(src_dir: Path, dst_dir: Path, names: set | None = None) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(src_dir.iterdir()):
        if p.suffix.lower() == ".json":
            continue
        if names is not None and p.name not in names:
            continue
        d = dst_dir / p.name
        if not d.exists():
            try:
                os.link(p, d)
            except OSError:
                shutil.copy2(p, d)


def make_mini() -> None:
    if (MINI / "train" / "_annotations.coco.json").exists():
        print("[skip] dataset_ssdd_mini 已存在"); return
    rng = random.Random(0)
    for split, n in (("train", N_TRAIN), ("valid", N_VALID)):
        data = json.loads((SRC / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        imgs = sorted(data["images"], key=lambda im: im["file_name"])
        keep = set(im["file_name"] for im in rng.sample(imgs, min(n, len(imgs))))
        data["images"] = [im for im in imgs if im["file_name"] in keep]
        ids = {im["id"] for im in data["images"]}
        data["annotations"] = [a for a in data["annotations"] if a["image_id"] in ids]
        link_tree(SRC / split, MINI / split, keep)
        (MINI / split / "_annotations.coco.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8")
        print(f"[mini/{split}] {len(data['images'])} 图 {len(data['annotations'])} 框")
    link_tree(SRC / "test", MINI / "test")  # test 全量 46 图（同 ghost_evalset 来源）
    shutil.copy2(SRC / "test" / "_annotations.coco.json",
                 MINI / "test" / "_annotations.coco.json")


def make_rf_layout() -> None:
    """把 ghost_evalset 的 inj/clean 包装成 roboflow 布局（test=注入/干净 46 图）。"""
    for tag in ("inj", "clean"):
        rf = GHOST / f"rf_{tag}"
        if (rf / "test" / "_annotations.coco.json").exists():
            continue
        for split in ("train", "valid"):  # 占位链接，防 setup 检查失败
            link_tree(MINI / split, rf / split)
            shutil.copy2(MINI / split / "_annotations.coco.json",
                         rf / split / "_annotations.coco.json")
        src = GHOST / f"ssdd_{tag}"
        link_tree(src, rf / "test")
        shutil.copy2(src / "_annotations.coco.json",
                     rf / "test" / "_annotations.coco.json")
        print(f"[rf_{tag}] test 布局就绪（46 图）")


def train(group: str, acm: bool) -> None:
    out = OUT / group
    if (out / "TRAIN_DONE").exists():
        print(f"[skip] {group} 已训练"); return
    cmd = [PY, "remote/train_acm.py", "--dataset_dir", MINI, "--output_dir", out,
           "--variant", "nano", "--resolution", RES, "--epochs", EPOCHS,
           "--batch_size", BS, "--grad_accum_steps", ACCUM, "--num_workers", 4,
           "--seed", SEED, "--early_stopping_patience", EPOCHS, "--no_multi_scale"]
    if not acm:
        cmd.append("--no-acm")
    sh(cmd, OUT / f"log_{group}.txt")
    (out / "TRAIN_DONE").write_text(CFG_NOTE, encoding="utf-8")


def evaluate(group: str, dataset_dir: Path, tag: str) -> Path:
    """eval_acm 在指定数据布局的 test 上推理（46 图），返回输出目录。"""
    out = OUT / "eval" / f"{group}_{tag}"
    if (out / "coco_results_test.json").exists():
        print(f"[skip] eval {group}_{tag}"); return out
    sh([PY, "remote/eval_acm.py", "--dataset_dir", dataset_dir, "--output_dir", out,
        "--ckpt", OUT / group / "checkpoint_best_total.pth",
        "--variant", "nano", "--resolution", RES, "--batch_size", BS, "--num_workers", 4,
        "--splits", "test", "--device", "cuda"], OUT / f"log_eval_{group}_{tag}.txt")
    return out


def attribution(group: str, dt_json: Path) -> None:
    """base 用 nosuppress 版检测；acm 用 PV 抑制版（即各自部署行为）。"""
    out = OUT / f"attr_{group}.json"
    if out.exists():
        print(f"[skip] attr {group}"); return
    sup = "nosuppress" if group == "base" else "sup"
    fname = f"coco_results_test_nosuppress.json" if group == "base" else "coco_results_test.json"
    sh([PY, "tools/ghost_attribution.py",
        "--gt", GHOST / "ssdd_inj" / "_annotations.coco.json",
        "--dt", dt_json,
        "--dt_clean", OUT / "eval" / f"{group}_clean" / fname,
        "--arts", GHOST / "ssdd_inj" / "artefacts.json",
        "--out", out, "--conf", 0.3], OUT / f"log_attr_{group}.txt")
    print(f"[attr/{group}] 口径={sup}")


def fppi(tag: str, dt_json: Path, name: str) -> None:
    out = FPPI_V2 / name
    if (out / "summary.json").exists():
        print(f"[skip] fppi {name}"); return
    sh([PY, "tools/fppi_eval.py", "--gt", GHOST / f"ssdd_{tag}" / "_annotations.coco.json",
        "--dt", dt_json, "--img_dir", GHOST / f"ssdd_{tag}", "--out", out,
        "--conf", 0.3], OUT / f"log_fppi_{name}.txt")


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def map50_95(res_json: Path, gt_json: Path) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    coco_gt = COCO(str(gt_json))
    dt = [d for d in read_json(res_json) if d["score"] >= 0.05]
    if not dt:
        return float("nan")
    ev = COCOeval(coco_gt, coco_gt.loadRes(dt), "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[0])


def frate(group: str) -> str:
    """伪影开火率（conf=0.3 下落在伪影 IoU≥0.3 内的检测）。

    注意: artefacts.json 的 kind 实际分 ghost/sidelobe 两类，ghost_firing_rate
    的 "ghost" 键为空口径（0/0）；真实鬼影细分在 ghost_o1/ghost_o2 键，
    汇总用 ALL（ghost_o1+o2+sidelobe）。
    """
    g = read_json(OUT / f"attr_{group}.json")["ghost_firing_rate"]
    d = g["ALL"]
    o1 = g.get("ghost_o1", {})
    sl = g.get("sidelobe", {})
    return (f"{d['rate']:.1%} ({d['fired']}/{d['total']})"
            f" · o1 {o1.get('rate', 0):.1%} ({o1.get('fired', 0)}/{o1.get('total', 0)})"
            f" · sl {sl.get('rate', 0):.1%} ({sl.get('fired', 0)}/{sl.get('total', 0)})")


def fpi(name: str) -> str:
    return f"{read_json(FPPI_V2 / name / 'summary.json')['subsets']['all']['FPPI']:.3f}"


def nfp(group: str) -> str:
    d = read_json(OUT / f"attr_{group}.json")
    return f"{d['n_new_fp']} / {d['n_new_fp_attributed']} ({d['new_fp_attributed_frac']:.0%})"


def summarize() -> None:
    gt = MINI / "test" / "_annotations.coco.json"
    ev = OUT / "eval"
    rows = [
        ("mAP50:95 SSDD test(46)", f"{map50_95(ev / 'base_test' / 'coco_results_test_nosuppress.json', gt):.3f}",
         f"{map50_95(ev / 'acm_test' / 'coco_results_test_nosuppress.json', gt):.3f}",
         f"{map50_95(ev / 'acm_test' / 'coco_results_test.json', gt):.3f}"),
        ("ghost firing (inj)", frate("base"), "-", frate("acm")),
        ("FPPI inj", fpi("mini_base_inj"), fpi("mini_acm_inj_nosup"), fpi("mini_acm_inj")),
        ("FPPI clean", fpi("mini_base_clean"), fpi("mini_acm_clean_nosup"), fpi("mini_acm_clean")),
        ("新发FP / 可归因", nfp("base"), "-", nfp("acm")),
    ]
    lines = ["# ACM 迷你预验证（RTX 3050）", "", f"配置: {CFG_NOTE}",
             "（判定看 ghost firing 显著降 + mAP 不塌；迷你设置下定性结论）", "",
             "| 指标 | mini_base | mini_acm(nosup) | mini_acm(PV抑制) |", "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_mini()
    make_rf_layout()
    train("base", acm=False)
    train("acm", acm=True)
    evaluate("base", MINI, "test")
    evaluate("acm", MINI, "test")
    evaluate("base", GHOST / "rf_clean", "clean")
    evaluate("acm", GHOST / "rf_clean", "clean")
    evaluate("base", GHOST / "rf_inj", "inj")
    evaluate("acm", GHOST / "rf_inj", "inj")
    attribution("base", OUT / "eval" / "base_inj" / "coco_results_test_nosuppress.json")
    attribution("acm", OUT / "eval" / "acm_inj" / "coco_results_test.json")
    fppi("inj", OUT / "eval" / "base_inj" / "coco_results_test_nosuppress.json", "mini_base_inj")
    fppi("clean", OUT / "eval" / "base_clean" / "coco_results_test_nosuppress.json", "mini_base_clean")
    fppi("inj", OUT / "eval" / "acm_inj" / "coco_results_test_nosuppress.json", "mini_acm_inj_nosup")
    fppi("inj", OUT / "eval" / "acm_inj" / "coco_results_test.json", "mini_acm_inj")
    fppi("clean", OUT / "eval" / "acm_clean" / "coco_results_test_nosuppress.json", "mini_acm_clean_nosup")
    fppi("clean", OUT / "eval" / "acm_clean" / "coco_results_test.json", "mini_acm_clean")
    summarize()
    print("\n[done] 全部完成 ->", OUT / "summary.md")


if __name__ == "__main__":
    main()
