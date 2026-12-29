# SPDX-License-Identifier: Apache-2.0
"""公共工具：随机种子、路径配置、COCO 读取、陆岸评分。"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parent.parent
_PATHS_CACHE = None


def load_paths() -> dict:
    """读取 configs/paths.json（带缓存），键缺失时回退到包内默认路径。"""
    global _PATHS_CACHE
    if _PATHS_CACHE is None:
        p = CODE_ROOT / "configs" / "paths.json"
        _PATHS_CACHE = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _PATHS_CACHE


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_coco(ann_path: str | Path) -> dict:
    """读取 COCO json，返回 images/annotations/categories 三段。"""
    return json.loads(Path(ann_path).read_text(encoding="utf-8"))


def find_coco_ann(split_dir: str | Path) -> Path:
    """在 roboflow/COCO 布局目录中定位标注文件。"""
    d = Path(split_dir)
    for name in ("_annotations.coco.json", "instances.json", "coco.json"):
        p = d / name
        if p.exists():
            return p
    raise FileNotFoundError(f"{d} 下未找到 COCO 标注文件(_annotations.coco.json)")


def land_score(img: np.ndarray) -> float:
    """陆岸(近岸)评分 ∈ [0,1]：亮区（疑似陆地/强杂波）贴边比例。

    SAR 图像中陆地通常表现为大面积高亮区域且与图像边缘相连。
    评分 = 与边缘连通的亮区像素占比。无 opencv 时退化为整体亮像素比例。
    """
    gray = img if img.ndim == 2 else img.mean(axis=2)
    mu, sd = gray.mean(), gray.std()
    bright = (gray > mu + 1.5 * max(sd, 1e-6)).astype(np.uint8)
    try:
        import cv2
        n, labels = cv2.connectedComponents(bright, connectivity=8)
        border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
        border.discard(0)
        if not border:
            return 0.0
        mask = np.isin(labels, list(border))
        return float(mask.mean())
    except ImportError:
        return float(bright.mean())


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
