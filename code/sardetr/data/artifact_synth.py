# SPDX-License-Identifier: Apache-2.0
"""N1 物理标定伪影合成注入管线（kimipaper/01 创新点 N1 的实现核心）。

物理背景（SAR 侧视成像）:
    - 方位模糊(azimuth ambiguity): PRF 欠采样导致目标沿方位向按整数倍模糊间隔复制成鬼影。
      一阶位移 Δx = λ·PRF·R / (2·v_s)（λ 波长, PRF 脉冲重复频率, R 斜距, v_s 平台速度），
      复制体强度随模糊阶数衰减（典型 ~-10 dB/阶，即幅度 ~0.3~0.5）。
    - 旁瓣(sidelobe): 强点目标的冲激响应呈十字/sinc 星芒，沿方位向与距离向伸展。
    - 散斑(speckle): 相干成像乘性噪声 x·Γ(L)/L（L 视数）。

本模块对训练样本按 GT 选择性注入以上伪影，并自动生成"伪影标签"（零人工标注成本），
供 ACM 匹配的双角色监督与 PV-head 训练使用。注入对象默认可按目标强度过滤（弱目标不产鬼影，
符合物理：模糊强度与目标 RCS 成正比）。

用法示例:
    from sardetr.data.artifact_synth import ArtifactInjector, SARParams
    inj = ArtifactInjector(SARParams.x_band_typical(), p=0.5, seed=0)
    out = inj(image_u8, boxes_xyxy)   # -> dict(image, boxes, artefact_boxes, artefact_kinds, artefact_source)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- 物理参数


@dataclass(frozen=True)
class SARParams:
    """SAR 成像物理参数（用于把鬼影位移换算为像素）。"""

    wavelength_m: float       # 载波波长 λ
    prf_hz: float             # 脉冲重复频率 PRF
    slant_range_m: float      # 场景中心斜距 R
    platform_speed_mps: float  # 平台速度 v_s
    az_pixel_spacing_m: float  # 方位向像素间隔 ρ_a
    rng_pixel_spacing_m: float = 1.0  # 距离向像素间隔 ρ_r

    def az_displacement_px(self, order: int = 1) -> float:
        """一阶方位模糊位移（像素）：Δx = λ·PRF·R / (2·v_s·ρ_a)。"""
        d = self.wavelength_m * self.prf_hz * self.slant_range_m / (2.0 * self.platform_speed_mps)
        return order * d / self.az_pixel_spacing_m

    def rng_displacement_px(self, order: int = 1) -> float:
        """一阶距离模糊位移（像素）：Δr = c/(2·PRF)·order / ρ_r（PRF 以距离采样率近似）。"""
        c = 299792458.0
        d = c / (2.0 * self.prf_hz) * order
        return d / self.rng_pixel_spacing_m

    @staticmethod
    def x_band_typical() -> "SARParams":
        """X 波段典型星载参数（TerraSAR-X 量级）。

        注意：全孔径参数算出的 PRF 折叠位移约 10^3 像素量级，通常超出小场景画面
        （真实鬼影多见于近距/低 PRF 或子孔径成像）。因此注入时 displacement 应作为
        超参扫描（E1 建议 {16,32,64,128}px），本参数类仅用于论文中把像素位移
        反推到物理量的标定示例（附录 B）。
        """
        return SARParams(
            wavelength_m=0.031, prf_hz=4000.0, slant_range_m=500_000.0,
            platform_speed_mps=7600.0, az_pixel_spacing_m=3.0, rng_pixel_spacing_m=3.0,
        )


# ---------------------------------------------------------------- 合成原语


def _as_float(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """uint8/float 统一为 float32[0,1]；返回(图像, 原本是否uint8)。"""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0, True
    return img.astype(np.float32), False


def _restore(img: np.ndarray, was_u8: bool) -> np.ndarray:
    if was_u8:
        return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return img


def shift_with_fill(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """平移图像，空出区域以 0 填充（鬼影移出画面即消失，符合物理）。"""
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    try:
        import cv2
        flag = cv2.INTER_LINEAR
        return cv2.warpAffine(img, M, (w, h), flags=flag, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    except ImportError:
        # 纯 numpy 实现（双线性）
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        sx, sy = xs - dx, ys - dy
        x0 = np.clip(np.floor(sx).astype(int), 0, w - 1)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y0 = np.clip(np.floor(sy).astype(int), 0, h - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)
        wx = (sx - x0).astype(np.float32)
        wy = (sy - y0).astype(np.float32)
        out = ((1 - wx)[..., None] * (1 - wy)[..., None] * img[y0, x0]
               + wx[..., None] * (1 - wy)[..., None] * img[y0, x1]
               + (1 - wx)[..., None] * wy[..., None] * img[y1, x0]
               + wx[..., None] * wy[..., None] * img[y1, x1])
        valid = ((sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1))[..., None]
        return (out * valid).astype(img.dtype)


def inject_azimuth_ghosts(
    img: np.ndarray,
    boxes: np.ndarray,
    displacement_px: float,
    decay: float = 0.45,
    max_order: int = 2,
    bright_thresh: float = 0.25,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """沿方位向(x 轴)注入模糊鬼影。

    对每个"强"目标(框内均值亮度 ≥ bright_thresh)生成 1..max_order 阶复制体：
    图像内容整体平移 k·Δx 后按 decay^k 衰减叠加。仅返回落在图内的鬼影框。
    返回 (合成图, [{box, order, source}])。
    """
    rng = rng or np.random.default_rng(0)
    out = img.copy()
    h, w = img.shape[:2]
    ghosts: list[dict] = []
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if img[y1:y2, x1:x2].mean() < bright_thresh:
            continue  # 弱目标不产生可辨鬼影
        for k in range(1, max_order + 1):
            if rng.random() > decay:  # 高阶以 decay 概率出现
                continue
            dx = k * displacement_px * (1 if rng.random() < 0.5 else -1)
            shifted = shift_with_fill(img, dx, 0.0)
            out = np.maximum(out, shifted * (decay ** k))  # 相干叠加近似取 max，避免过曝
            gx1, gx2 = x1 + dx, x2 + dx
            ix1, ix2 = max(0, int(round(gx1))), min(w, int(round(gx2)))
            if ix2 - ix1 >= 2:  # 图内可见部分才记标签
                ghosts.append({"box": [float(ix1), float(y1), float(ix2), float(y2)],
                               "order": k, "source": i})
    return out, ghosts


def inject_sidelobes(
    img: np.ndarray,
    boxes: np.ndarray,
    strength: float = 0.35,
    arm_len_frac: float = 0.15,
    decay_power: float = 2.0,
    bright_thresh: float = 0.35,
) -> tuple[np.ndarray, list[dict]]:
    """为强点目标注入十字旁瓣星芒。

    核：两正交臂，幅度 strength·(1-d/arm)^decay_power。在目标扩展 ROI 内加性叠加并截断。
    返回 (合成图, [{box, source}])。旁瓣框取两臂线段的外接框。
    """
    h, w = img.shape[:2]
    out = img.copy()
    lobes: list[dict] = []
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in b]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue
        xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
        if img[yi1:yi2, xi1:xi2].mean() < bright_thresh:
            continue
        arm = int(max(bw, bh, 4) * arm_len_frac * 2.0)
        k = np.zeros((2 * arm + 1, 2 * arm + 1), dtype=np.float32)
        for d in range(1, arm + 1):
            v = strength * (1.0 - d / (arm + 1)) ** decay_power
            k[arm, arm + d] = v
            k[arm, arm - d] = v
            k[arm + d, arm] = v
            k[arm - d, arm] = v
        rx1, ry1 = max(0, int(cx) - arm), max(0, int(cy) - arm)
        rx2, ry2 = min(w, int(cx) + arm + 1), min(h, int(cy) + arm + 1)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        kx1, ky1 = rx1 - (int(cx) - arm), ry1 - (int(cy) - arm)
        sub = out[ry1:ry2, rx1:rx2]
        out[ry1:ry2, rx1:rx2] = sub + k[ky1:ky1 + (ry2 - ry1), kx1:kx1 + (rx2 - rx1)][..., None] if sub.ndim == 3 else sub + k[ky1:ky1 + (ry2 - ry1), kx1:kx1 + (rx2 - rx1)]
        lobes.append({"box": [float(rx1), float(cy - arm), float(rx2), float(cy + arm)],
                      "source": i})
        lobes.append({"box": [float(cx - arm), float(ry1), float(cx + arm), float(ry2)],
                      "source": i})
    return np.clip(out, 0.0, 1.0), lobes


def add_speckle(img: np.ndarray, n_looks: int = 4, rng: np.random.Generator | None = None) -> np.ndarray:
    """乘性散斑：x' = x · Γ(L)/L，L=n_looks。"""
    rng = rng or np.random.default_rng(0)
    noise = rng.gamma(n_looks, 1.0 / n_looks, size=img.shape[:2])
    noise = noise[..., None] if img.ndim == 3 else noise
    return np.clip(img * noise.astype(np.float32), 0.0, 1.0)


# ---------------------------------------------------------------- 注入器


@dataclass
class InjectConfig:
    """注入强度配置（论文 4.2 节敏感性扫描的对象）。"""

    az_displacement_px: float = 96.0   # 一阶方位模糊位移(像素)，可用 SARParams 折算
    az_decay: float = 0.45             # 强度衰减系数/阶
    az_max_order: int = 2
    ghost_prob: float = 0.5            # 每个强目标注入鬼影的概率
    sidelobe_prob: float = 0.3
    sidelobe_strength: float = 0.35
    speckle_nlooks: int = 0            # 0 = 不注入散斑（默认交给 RF-DETR 官方增强）
    brightness_thresh: float = 0.25


class ArtifactInjector:
    """按配置对单张图注入伪影，返回原目标 + 伪影标签。"""

    def __init__(self, cfg: InjectConfig | None = None, seed: int = 42):
        self.cfg = cfg or InjectConfig()
        self.rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray, boxes_xyxy: np.ndarray) -> dict:
        """输入 uint8 或 float 图像 + (N,4) xyxy 框，返回注入结果字典。"""
        img, was_u8 = _as_float(image)
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        cfg = self.cfg
        art_boxes: list[list[float]] = []
        art_kinds: list[str] = []
        art_source: list[int] = []

        if cfg.ghost_prob > 0 and len(boxes):
            sel = boxes[self.rng.random(len(boxes)) < cfg.ghost_prob]
            if len(sel):
                img, ghosts = inject_azimuth_ghosts(
                    img, sel, cfg.az_displacement_px, cfg.az_decay, cfg.az_max_order,
                    cfg.brightness_thresh, self.rng)
                for g in ghosts:
                    art_boxes.append(g["box"])
                    art_kinds.append(f"ghost_o{g['order']}")
                    art_source.append(g["source"])

        if cfg.sidelobe_prob > 0 and len(boxes):
            sel = boxes[self.rng.random(len(boxes)) < cfg.sidelobe_prob]
            if len(sel):
                img, lobes = inject_sidelobes(img, sel, cfg.sidelobe_strength,
                                              bright_thresh=cfg.brightness_thresh + 0.1)
                for g in lobes:
                    art_boxes.append(g["box"])
                    art_kinds.append("sidelobe")
                    art_source.append(g["source"])

        if cfg.speckle_nlooks > 0:
            img = add_speckle(img, cfg.speckle_nlooks, self.rng)

        return {
            "image": _restore(np.clip(img, 0.0, 1.0), was_u8),
            "boxes": boxes,                       # 物理目标（不变）
            "artefact_boxes": np.asarray(art_boxes, dtype=np.float32).reshape(-1, 4),
            "artefact_kinds": art_kinds,           # ghost_o1/ghost_o2/sidelobe
            "artefact_source": art_source,         # 每个伪影对应的源目标下标（one-to-few 松弛监督）
        }
