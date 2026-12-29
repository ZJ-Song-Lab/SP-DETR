# SPDX-License-Identifier: Apache-2.0
"""M0-1：SSDD 近岸场景伪影出现率 —— 人工检视辅助工具（kimipaper/03 §2）。

通过标准（M0-1）: 近岸图中 方位模糊鬼影/旁瓣/强杂波 的出现率 ≥10% 且可辨识，
否则 N1 降级为"强散射杂波/旁瓣感知匹配"版本（合成注入机制不变）。

流程:
    1) sample 模式：对测试集全部图片计算 land_score（亮区贴边比例，见 sardetr.utils），
       按近岸程度优先抽 N 张（默认 200），生成
         - contact_sheet_XX.png  缩略图拼图（带编号/GT框/评分，供快速过图）
         - review_images/        选中图原尺寸副本（供放大检视伪影细节）
         - review_template.csv   人工填写模板（has_ghost / has_sidelobe / has_clutter / notes）
    2) summarize 模式：读回填写完的 CSV，统计出现率并写 summary.json，给出 M0-1 判定。

用法（在 code/ 目录下）:
    python tools/m0_artifact_inspect.py sample --num 200
    python tools/m0_artifact_inspect.py summarize --csv runs/m0_artifact_inspect/review_filled.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 允许以 tools/xxx.py 方式运行
from sardetr.utils import ensure_dir, find_coco_ann, land_score, load_paths, read_coco, set_seed

THUMB = 256  # 缩略图边长
COLS = 5     # 拼图列数

import cv2  # 需求见 requirements.txt（退化处理见 _load_img）


def _load_img(p: Path) -> np.ndarray | None:
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _draw_boxes(img: np.ndarray, boxes_xyxy: list[list[float]]) -> np.ndarray:
    """boxes 为绝对像素 xyxy。"""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for x1, y1, x2, y2 in boxes_xyxy:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
    return out


def sample(args) -> None:
    set_seed(42)
    ann_path = Path(args.ann) if args.ann else Path(load_paths()["dataset_ssdd"]) / "test" / "_annotations.coco.json"
    img_root = Path(args.img_root) if args.img_root else ann_path.parent
    out = ensure_dir(args.out)
    review_dir = ensure_dir(out / "review_images")

    coco = read_coco(ann_path)
    # file_name -> 绝对像素框 / 图尺寸（一次建表）
    boxes_by_name: dict[str, list[list[float]]] = {}
    size_by_name: dict[str, tuple[int, int]] = {}
    for im in coco["images"]:
        size_by_name[im["file_name"]] = (int(im["width"]), int(im["height"]))
    for a in coco["annotations"]:
        im = next(im for im in coco["images"] if im["id"] == a["image_id"])
        x, y, w, h = a["bbox"]
        boxes_by_name.setdefault(im["file_name"], []).append([x, y, x + w, y + h])

    print(f"[M0-1] 计算 land_score: {len(coco['images'])} 张 ...")
    scored = []
    for im in tqdm(coco["images"]):
        p = img_root / im["file_name"]
        if not p.exists():
            continue
        img = _load_img(p)
        if img is None:
            continue
        scored.append({"file_name": im["file_name"], "path": str(p), "land_score": land_score(img)})

    rng = np.random.default_rng(42)
    if args.mode == "nearshore":
        scored.sort(key=lambda d: d["land_score"], reverse=True)
    else:
        rng.shuffle(scored)
    picked = scored[: args.num]

    sheets, thumbs = [], []
    for idx, item in enumerate(tqdm(picked, desc="生成检视物料")):
        img = _load_img(Path(item["path"]))
        vis = _draw_boxes(img, boxes_by_name.get(item["file_name"], []))
        h, w = vis.shape[:2]
        s = THUMB / max(h, w)
        thumb = cv2.resize(vis, (max(1, int(w * s)), max(1, int(h * s))))
        cv2.putText(thumb, f"#{idx} s={item['land_score']:.2f}", (3, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        thumbs.append(thumb)
        shutil.copy2(item["path"], review_dir / item["file_name"])
        if len(thumbs) == COLS * 4:  # 每页 20 张
            sheets.append(thumbs)
            thumbs = []
    if thumbs:
        sheets.append(thumbs)

    def _pad(t: np.ndarray, oh: int, ow: int) -> np.ndarray:
        return np.pad(t, ((0, oh - t.shape[0]), (0, ow - t.shape[1]), (0, 0)))

    for si, sheet in enumerate(sheets):
        rows = []
        for r in range((len(sheet) + COLS - 1) // COLS):
            row = sheet[r * COLS:(r + 1) * COLS]
            row = [_pad(t, THUMB, THUMB) for t in row]
            while len(row) < COLS:  # 末行补齐
                row.append(np.zeros((THUMB, THUMB, 3), np.uint8))
            rows.append(np.hstack(row))
        cv2.imwrite(str(out / f"contact_sheet_{si:02d}.png"), np.vstack(rows))

    with open(out / "review_template.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["idx", "file_name", "land_score", "has_ghost", "has_sidelobe", "has_clutter", "notes"])
        for idx, item in enumerate(picked):
            w.writerow([idx, item["file_name"], f"{item['land_score']:.4f}", "", "", "", ""])

    print(f"\n[M0-1] 完成 -> {out}")
    print(f"  共 {len(picked)} 张（模式 {args.mode}）；填完 CSV 三列(0/1)后运行 summarize")


def summarize(args) -> None:
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    n = len(rows)
    yes = lambda v: str(v).strip() in ("1", "y", "Y", "是")
    res = {"total": n, "mode": args.mode}
    for key in ("has_ghost", "has_sidelobe", "has_clutter"):
        cnt = sum(1 for r in rows if yes(r.get(key, "")))
        res[key] = {"count": cnt, "rate": round(cnt / max(n, 1), 4)}
    any_cnt = sum(1 for r in rows if any(yes(r.get(k, "")) for k in ("has_ghost", "has_sidelobe", "has_clutter")))
    res["any_artifact"] = {"count": any_cnt, "rate": round(any_cnt / max(n, 1), 4)}
    res["pass_m0_1"] = bool(res["any_artifact"]["rate"] >= 0.10)
    out = Path(args.csv).parent / "summary.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n判定: {'通过(≥10%)，N1 用完整版' if res['pass_m0_1'] else '未通过(<10%)，N1 降级为杂波/旁瓣感知版本'}"
          f" -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="M0-1 伪影出现率人工检视辅助")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("sample", help="抽取近岸图并生成检视物料")
    sp.add_argument("--ann", default=None, help="COCO 标注文件（默认取 paths.json 中 dataset_ssdd/test）")
    sp.add_argument("--img_root", default=None, help="图片根目录（默认与标注同目录）")
    sp.add_argument("--out", default="runs/m0_artifact_inspect")
    sp.add_argument("--num", type=int, default=200)
    sp.add_argument("--mode", choices=["nearshore", "random"], default="nearshore")
    sp.set_defaults(func=sample)
    ss = sub.add_parser("summarize", help="统计人工填写结果")
    ss.add_argument("--csv", required=True)
    ss.add_argument("--mode", choices=["nearshore", "random"], default="nearshore")
    ss.set_defaults(func=summarize)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
