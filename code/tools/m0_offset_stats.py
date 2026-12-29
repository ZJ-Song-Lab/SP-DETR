# SPDX-License-Identifier: Apache-2.0
"""M0-2：可变形解码注意力偏移量分布统计（COCO vs SSDD）—— 预验证 N2 的 offset-collapse 论断。

通过标准（M0-2）: SSDD 上学习到的采样偏移方差显著小于 COCO（偏移坍缩），
支撑"可变形性对 SAR 紧凑目标是过参数化"的论断（论文图 3 的数据来源）。

方法:
    加载 COCO 预训练 RF-DETR（偏移行为与类别头无关），对每张图前向推理，
    hook 每个 MSDeformAttn 的 sampling_offsets 线性层，收集 (N,Q,H,L,P,2) 偏移，
    按数据集聚合分布统计（均值/方差/分位数/坍缩率），输出 json + 对比图。

用法（在 code/ 目录下）:
    python tools/m0_offset_stats.py --variant nano \
        --ssdd_dir dataset_ssdd/test --coco_dir <COCO val2017 目录> \
        --out runs/m0_offset_stats
    无本地 COCO 图时加 --download_coco，将自动缓存 80 张 val2017 图。

产出:
    offsets_stats.json        每模块×数据集聚合统计（论文表/图数据源）
    offsets_per_image.csv     逐图偏移幅值均值（可做显著性检验）
    fig_offset_compare.png    COCO vs SSDD 对比图（条形图 + 直方图）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sardetr.utils import ensure_dir, set_seed

# COCO val2017 子集（常用图，用于偏移分布参照；如需扩充自行加 id）
COCO_VAL_IDS = [
    "000000039769", "000000000139", "000000000285", "000000000632", "000000000724",
    "000000000776", "000000000802", "000000000872", "000000000885", "000000001000",
    "000000001268", "000000001296", "000000001353", "000000001425", "000000001490",
    "000000001503", "000000001532", "000000001675", "000000001761", "000000001818",
    "000000001993", "000000002006", "000000002149", "000000002153", "000000002261",
    "000000002299", "000000002431", "000000002473", "000000002532", "000000002587",
    "000000002592", "000000002685", "000000002823", "000000003033", "000000003168",
    "000000003188", "000000003194", "000000003207", "000000003252", "000000003255",
    "000000003286", "000000003310", "000000003432", "000000003451", "000000003503",
    "000000003558", "000000003666", "000000003782", "000000003845", "000000003934",
    "000000004134", "000000004279", "000000004297", "000000004471", "000000004765",
    "000000005001", "000000005037", "000000005114", "000000005209", "000000005227",
    "000000005255", "000000005321", "000000005359", "000000005365", "000000005419",
    "000000005783", "000000006037", "000000006063", "000000006101", "000000006138",
    "000000006177", "000000006213", "000000006317", "000000006793", "000000007088",
    "000000007196", "000000007226", "000000007388", "000000007404", "000000007429",
]


def download_coco_subset(coco_dir: Path, n: int = 80) -> None:
    coco_dir.mkdir(parents=True, exist_ok=True)
    base = "http://images.cocodataset.org/val2017/{}.jpg"
    for fid in tqdm(COCO_VAL_IDS[:n], desc="下载 COCO val2017 子集"):
        dst = coco_dir / f"{fid}.jpg"
        if dst.exists():
            continue
        try:
            urllib.request.urlretrieve(base.format(fid), dst)
        except Exception as e:  # 网络受限时跳过，至少保留已有图
            print(f"  [warn] 下载失败 {fid}: {e}")


class OffsetCollector:
    """对 RF-DETR 模型所有 MSDeformAttn 挂偏移采集钩子。"""

    def __init__(self, model: torch.nn.Module):
        self.modules: dict[str, torch.nn.Module] = {}
        self.raw: dict[str, list[np.ndarray]] = {}   # name -> [ (Q*H*L*P*2,) per image ]
        found = 0
        for name, mod in model.named_modules():
            if type(mod).__name__ == "MSDeformAttn" and hasattr(mod, "sampling_offsets"):
                self.modules[name] = mod
                self.raw[name] = []
                h = mod.sampling_offsets.register_forward_hook(self._make_hook(name))
                found += 1
        if found == 0:
            raise RuntimeError("未找到 MSDeformAttn 模块：请确认 rfdetr 已安装且模型为 RF-DETR")
        print(f"[hook] 已挂接 {found} 个 MSDeformAttn 偏移钩子")

    def _make_hook(self, name: str):
        def hook(module, args, output):
            # output: (N, Q, H*L*P*2) -> 保存绝对偏移（像素，各层特征尺度）
            out = output.detach().float().cpu().numpy().reshape(-1)
            self.raw[name].append(out.astype(np.float32))
        return hook

    def stats(self) -> dict[str, dict]:
        """每个模块聚合统计。"""
        out = {}
        for name, arrays in self.raw.items():
            if not arrays:
                continue
            off = np.concatenate(arrays)              # (M,) 全部偏移分量
            abs_off = np.abs(off)
            out[name] = {
                "n_samples": int(off.size),
                "mean": float(off.mean()),
                "std": float(off.std()),
                "mean_abs": float(abs_off.mean()),
                "p50_abs": float(np.percentile(abs_off, 50)),
                "p90_abs": float(np.percentile(abs_off, 90)),
                "p99_abs": float(np.percentile(abs_off, 99)),
                "collapse_ratio_le1px": float((abs_off <= 1.0).mean()),  # 偏移坍缩率：|off|≤1px 占比
                "frac_le0_5px": float((abs_off <= 0.5).mean()),
            }
        return out


def collect(detr, collector: OffsetCollector, img_dir: Path, max_images: int) -> None:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in exts][:max_images]
    for p in tqdm(paths, desc=f"前向 {img_dir.name}"):
        try:
            detr.predict(str(p))  # 仅触发前向；检测结果与本统计无关
        except Exception as e:
            print(f"  [warn] 跳过 {p.name}: {e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="M0-2 可变形偏移量分布统计")
    ap.add_argument("--variant", default="nano", choices=["nano", "small", "base"])
    ap.add_argument("--ssdd_dir", default="dataset_ssdd/test")
    ap.add_argument("--coco_dir", default=None, help="COCO 图片目录（默认自动下载到 runs/m0_cache/coco）")
    ap.add_argument("--download_coco", action="store_true")
    ap.add_argument("--max_images", type=int, default=100)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--ckpt", default=None,
                    help="微调 checkpoint（如 M1 checkpoint_best_total.pth，'model' 键），加载后统计其偏移行为")
    ap.add_argument("--resolution", type=int, default=None,
                    help="checkpoint 对应训练分辨率（--ckpt 时必填，如 512）")
    ap.add_argument("--out", default="runs/m0_offset_stats")
    args = ap.parse_args()

    set_seed(42)
    out = ensure_dir(args.out)
    coco_dir = Path(args.coco_dir) if args.coco_dir else Path("runs/m0_cache/coco")
    if args.download_coco or not coco_dir.exists() or not any(coco_dir.iterdir()):
        download_coco_subset(coco_dir, n=args.max_images)
    if not Path(args.ssdd_dir).is_dir():
        raise SystemExit(f"SSDD 目录不存在: {args.ssdd_dir}（先运行 prepare_dataset.py）")

    from rfdetr import RFDETRBase, RFDETRNano, RFDETRSmall
    variant_cls = {"nano": RFDETRNano, "small": RFDETRSmall, "base": RFDETRBase}[args.variant]
    if args.ckpt:
        # 微调 checkpoint（与 remote/eval_ssdd.py 加载契约一致：cls(num_classes=1, resolution=R) + strict load）
        if args.resolution is None:
            raise SystemExit("--ckpt 需要同时指定 --resolution（与训练时一致，如 512）")
        detr = variant_cls(num_classes=1, resolution=args.resolution)
        ckpt = torch.load(args.ckpt, map_location="cpu")
        detr.model.model.load_state_dict(ckpt["model"], strict=True)
        print(f"[model] RF-DETR-{args.variant} 微调权重: {args.ckpt} (resolution={args.resolution})")
    else:
        detr = variant_cls()  # COCO 预训练权重，num_classes=80 保证权重严格加载
        print(f"[model] RF-DETR-{args.variant} (COCO 预训练)，统计偏移行为与类别头无关")
    if args.device != "auto":
        device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
        # RFDETR 包装层级: detr.model 是 ModelContext（无 .to()），detr.model.model 才是 nn.Module
        detr.model.model.to(device)
    print(f"[model] RF-DETR-{args.variant} (COCO 预训练)，统计偏移行为与类别头无关")

    results, collectors = {}, {}
    for tag, img_dir in (("ssdd", Path(args.ssdd_dir)), ("coco", coco_dir)):
        collector = OffsetCollector(detr.model.model)
        collect(detr, collector, img_dir, args.max_images)
        results[tag] = collector.stats()
        collectors[tag] = collector

    # 逐图 CSV（供配对显著性检验）：collector.raw[name] 每个元素即一张图的偏移
    with open(out / "offsets_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "module", "image_idx", "mean_abs_offset_px", "std_offset_px"])
        for tag, img_dir in (("ssdd", Path(args.ssdd_dir)), ("coco", coco_dir)):
            collector = collectors[tag]
            for m, arrays in collector.raw.items():
                for i, arr in enumerate(arrays):
                    w.writerow([tag, m, i, f"{np.abs(arr).mean():.4f}", f"{arr.std():.4f}"])

    summary = {"variant": args.variant, "max_images": args.max_images,
               "ckpt": args.ckpt, "resolution": args.resolution,
               "modules": results,
               "verdict": {
                   "collapsed_on_ssdd": all(
                       results["ssdd"][m]["std"] < results["coco"][m]["std"]
                       for m in results["ssdd"] if m in results["coco"]),
                   "note": "SSDD 各解码层偏移 std 均小于 COCO 即判定坍缩成立（M0-2 通过）",
               }}
    (out / "offsets_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 对比图（需要 matplotlib）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未装 matplotlib，跳过绘图（pip install matplotlib）")
        return

    mod_names = [m for m in results["ssdd"] if m in results["coco"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(mod_names))
    wdt = 0.35
    axes[0].bar(x - wdt / 2, [results["coco"][m]["mean_abs"] for m in mod_names], wdt, label="COCO")
    axes[0].bar(x + wdt / 2, [results["ssdd"][m]["mean_abs"] for m in mod_names], wdt, label="SSDD")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace("cross_attn", "ca") for m in mod_names], rotation=20, fontsize=8)
    axes[0].set_ylabel("mean |offset| (px)")
    axes[0].set_title("Offset magnitude: COCO vs SSDD")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # 每层偏移分位数曲线（p50 实线 / p99 虚线）
    for tag, color in (("coco", "tab:blue"), ("ssdd", "tab:orange")):
        p50 = [results[tag][m]["p50_abs"] for m in mod_names]
        p99 = [results[tag][m]["p99_abs"] for m in mod_names]
        axes[1].plot(x, p50, "o-", color=color, label=f"{tag} p50")
        axes[1].plot(x, p99, "s--", color=color, alpha=0.5, label=f"{tag} p99")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace("cross_attn", "ca") for m in mod_names], rotation=20, fontsize=8)
    axes[1].set_ylabel("|offset| (px)")
    axes[1].set_title("Offset quantiles per decoder layer")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "fig_offset_compare.png", dpi=150)
    print(f"\n[M0-2] 完成 -> {out}/offsets_stats.json, fig_offset_compare.png")
    v = summary["verdict"]["collapsed_on_ssdd"]
    print(f"判定: {'坍缩成立（M0-2 通过）' if v else '坍缩不成立，N2 需弱版本（采样点削减+静态化）'}")


if __name__ == "__main__":
    main()
