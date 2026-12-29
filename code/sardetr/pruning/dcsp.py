# SPDX-License-Identifier: Apache-2.0
"""N3 DCSP：检测感知的类专属结构化剪枝（Detection-aware Class-Specific Pruning）。

定位（kimipaper/01 创新点 N3）：把 NuWa（arXiv 2504.03118，分类免训练类专属剪枝）
扩展到检测。检测与分类的关键差异使显著性结构完全不同:
    - 检测的"类专属" ≈ 尺度层级专属（P3/P4/P5 各服务小/中/大目标）+ 损失分项专属
      （cls / L1 / GIoU）+ 匹配专属（匈牙利匹配决定哪些查询承担监督）;
    - 剪枝对象: 通道（conv1x1 / Linear）与注意力头维（ca_nheads、自注意力头）;
    - 准则: 校准式显著性——前向少量校准批，记录通道对各检测损失分项贡献的二阶近似
      （对角 Fisher 风格，NuWa 的 calibration 思路）或对小目标定位损失的敏感性
      （梯度幅值），闭式求解每通道保留分数。

参考实现: background/NuWa-main（分类版，仅作准则对照，E6 消融中的 baseline 准则）。

当前状态: 骨架与接口；校准钩子依赖训练循环提供损失分项，随 M4 接入。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn


@dataclass
class DCSPConfig:
    """剪枝配置（E6 扫描对象）。"""

    ratio: float = 0.3                      # 目标剪枝率（FLOPs 削减比例）
    granularity: str = "channel"            # channel | attention_head
    criterion: str = "detection_fisher"     # detection_fisher | gradient_magnitude | nuwa_classification
    calib_batches: int = 32                 # 校准批数（免训练：仅前向+反向记录，不更新权重）
    protect_stages: tuple[str, ...] = ()    # 不剪的模块名前缀（如分类头/PV-head）


class DCSPPruner:
    """校准 → 显著性 → 闭式剪枝 → 生成剪枝掩码（静态 shape，单类 ship 场景适用）。

    使用流程（M4 接入后）:
        pruner = DCSPPruner(model, DCSPConfig(ratio=0.3))
        pruner.register_calib_hooks()                 # 在训练器上挂损失分项钩子
        for batch in calib_loader: pruner.calibrate(batch)
        masks = pruner.compute_significance().solve() # 闭式求解每通道保留掩码
        pruner.apply(masks)                           # 原位剪枝（conv1x1 置零 + 下游置零）
        # 轻量恢复训练（检测损失 + 蒸馏正则，论文 3.4.3）
    """

    def __init__(self, model: nn.Module, cfg: DCSPConfig | None = None):
        self.model = model
        self.cfg = cfg or DCSPConfig()
        self.records: dict[str, list[Tensor]] = {}

    # ---------------------------------------------------------------- 校准
    def register_calib_hooks(self, criterion_module: nn.Module | None = None) -> None:
        """挂钩子记录各损失分项对激活/权重的梯度贡献。

        criterion_module: rfdetr criterion（其 forward 返回 dict[str, Tensor] 损失分项）。
        通过 hook 各分项的 backward 梯度累积二阶近似（Fisher 对角）。
        TODO(M4): 与 rfdetr criterion 的返回键对齐（loss_ce/loss_bbox/loss_giou 及 IA-BCE 分项）。
        """
        raise NotImplementedError("M4 阶段实现：需 criterion 暴露分项损失张量")

    @torch.no_grad()
    def calibrate(self, batch: dict) -> None:
        """跑一个校准批（前向 + 分项反向）。需先 register_calib_hooks。"""
        raise NotImplementedError

    # ---------------------------------------------------------------- 显著性
    def compute_significance(self) -> "DCSPPruner":
        """按 cfg.criterion 聚合 records -> 每通道显著性分数。"""
        raise NotImplementedError

    def solve(self) -> dict[str, Tensor]:
        """闭式求解：显著性分数排序取 Top-(1-ratio)（NuWa 的闭式解，检测版改 score 定义）。"""
        raise NotImplementedError

    # ---------------------------------------------------------------- 应用
    def apply(self, masks: dict[str, Tensor]) -> None:
        """按掩码原位剪枝：conv/linear 输出通道与下游输入通道同步置零。"""
        raise NotImplementedError
