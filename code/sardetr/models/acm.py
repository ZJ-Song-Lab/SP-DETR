"""N1 ACM：伪影感知匹配（Artefact-Consistent Matching）。

最小闭环实现（SP-DETR 论文 3.6 节松弛匹配）：

匈牙利匹配在 [物理GT | 伪影辅助列] 联合代价矩阵上做：
    - 物理列用原代价（cls focal + bbox L1 + GIoU），完全复用
      ``rfdetr.models.matcher.HungarianMatcher`` 的紧凑代价计算
      （``_compute_compact_detection_cost_matrix``），保证与基线一致；
    - 伪影列只用框代价（``cost_bbox * L1 + cost_giou * (-GIoU)``，无类别代价），
      乘 ``lam_art``（任务设计：无类别代价，默认 1.0；旧接口的 0.5 作为可扫参数保留）。
    - 匹配到物理列的查询 -> 正常检测损失 + PV 标签 0；
    - 匹配到伪影列的查询 -> 不进检测损失（正样本侧）+ PV 标签 1；
    - 同一物理目标的多个鬼影复制体各占一列，天然实现 one-to-few。

调用约定（与 RF-DETR criterion 兼容）：
    - ``forward(outputs, targets, group_detr, target_side_safety)``：退化/验证路径，
      直接委托父类（targets 无 artefact 键时 criterion 走这条路）。
    - ``forward_acm(outputs, targets, group_detr)``：松弛匹配，返回
      ``(phys_indices, art_indices)``，均为 per-image ``(query_idx, target_idx)``
      列表（art_indices 的 target_idx 指向该图的 artefact_boxes 行）。
      由 ``sardetr.models.acm_criterion.ArtefactConsistentCriterion`` 逐层调用。

group_detr 语义：与基线一致，每组 query（nano 训练时 13 组 × 100）独立对
联合目标列做一次线性分配；返回的 query 行号是全展平索引。
"""

from __future__ import annotations

import torch
from torch import Tensor

from rfdetr.models import _assignment
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class ArtefactConsistentMatcher(HungarianMatcher):
    """在 [物理GT | 伪影辅助列] 联合代价矩阵上做匈牙利匹配的 matcher。

    构造参数与父类完全一致（通过 deepcopy + 类交换得到实例，见
    ``sardetr.training.acm_setup.install_acm``），新增实例属性：

    Attributes:
        lam_art: 伪影辅助列代价的乘子（1.0 = 严格"只用框代价"）。
    """

    #: 伪影列代价乘子，默认 1.0（设计：伪影列只用框代价，无类别代价）。
    lam_art: float = 1.0

    # ------------------------------------------------------------------ #
    # 退化路径：criterion 在非 ACM 模式（验证 / targets 无 artefact 键）调用。
    # 必须接受父类 forward 的全部 kwargs（group_detr / target_side_safety）。
    # ------------------------------------------------------------------ #
    def forward(
        self,
        outputs: dict[str, Tensor],
        targets: list[dict[str, Tensor]],
        group_detr: int = 1,
        target_side_safety=None,
    ) -> list[tuple[Tensor, Tensor]]:
        return super().forward(
            outputs, targets, group_detr=group_detr, target_side_safety=target_side_safety
        )

    # ------------------------------------------------------------------ #
    # ACM 松弛匹配
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def forward_acm(
        self,
        outputs: dict[str, Tensor],
        targets: list[dict[str, Tensor]],
        group_detr: int = 1,
    ) -> tuple[list[tuple[Tensor, Tensor]], list[tuple[Tensor, Tensor]]]:
        """联合 [物理 | 伪影] 匹配。

        Args:
            outputs: 单层输出 dict（含 pred_logits [bs, Q_total, C]、pred_boxes [bs, Q_total, 4]）。
            targets: per-image dict，须含 boxes（归一化 cxcywh）与 artefact_boxes（可为空 [0,4]）。
            group_detr: query 分组数（训练时 = criterion.group_detr）。

        Returns:
            (phys_indices, art_indices)：与基线 indices 同构的 per-image
            (query_idx, target_idx) 列表；art 的 target_idx ∈ [0, M_i)。
        """
        sizes = [int(t["boxes"].shape[0]) for t in targets]
        art_list = [t.get("artefact_boxes") for t in targets]
        art_sizes = [0 if b is None else int(b.shape[0]) for b in art_list]

        # 物理列紧凑代价 [Q_total, sum(n_i)]：复用父类（cls+bbox+giou，与基线逐位一致）
        phys_cost = self._compute_compact_detection_cost_matrix(outputs, targets)

        # 按图拼 [物理块 | 伪影块]，再横向拼接成联合紧凑矩阵
        joint_blocks: list[Tensor] = []
        offset = 0
        for i, m_i in enumerate(art_sizes):
            blk = phys_cost[:, offset : offset + sizes[i]]
            offset += sizes[i]
            if m_i > 0:
                blk = torch.cat(
                    [blk, self._artefact_cost_block(outputs, i, art_list[i])], dim=1
                )
            joint_blocks.append(blk)
        joint = torch.cat(joint_blocks, dim=1) if joint_blocks else phys_cost[:, :0]
        joint_sizes = [n + m for n, m in zip(sizes, art_sizes)]

        if sum(joint_sizes) == 0 or joint.shape[0] == 0:
            empty = (torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))
            return [empty] * len(targets), [empty] * len(targets)

        # 设备无关求解：CUDA 走 torch_linear_assignment（SciPy 路径
        # _assign_compact_cost_matrix 会把 CUDA 张量转 numpy 而崩溃），
        # CPU 由依赖内部回退 SciPy。单层包一层 list 取 [0]，
        # 与 matcher.py 自身的单层用法一致。
        indices = _assignment.assign_many_bucketed([joint], joint_sizes, group_detr)[0]

        phys_indices: list[tuple[Tensor, Tensor]] = []
        art_indices: list[tuple[Tensor, Tensor]] = []
        for i, (src, col) in enumerate(indices):
            is_art = col >= sizes[i]
            phys_indices.append((src[~is_art], col[~is_art]))
            art_indices.append((src[is_art], col[is_art] - sizes[i]))
        return phys_indices, art_indices

    def _artefact_cost_block(
        self, outputs: dict[str, Tensor], img_idx: int, art_boxes: Tensor
    ) -> Tensor:
        """单图伪影列代价 [Q_total, M]（只用框代价，无类别代价）。

        与父类紧凑路径同构：L1 走 ``_resolve_l1_cost()``（尊重 torch.compile 配置），
        GIoU 直接调用 ``generalized_box_iou``（[N,4]x[M,4] -> [N,M]）。
        """
        out_boxes = outputs["pred_boxes"][img_idx]  # [Q, 4] cxcywh 归一化
        art = art_boxes.to(device=out_boxes.device, dtype=out_boxes.dtype)
        if art.shape[0] == 0:
            return out_boxes.new_zeros((out_boxes.shape[0], 0))

        q = out_boxes.shape[0]
        # 批量维补 1 以匹配 pairwise L1 的 3D 调用约定
        l1 = self._resolve_l1_cost()(out_boxes[None], art[None])[0]  # [Q, M]
        assert l1.shape[0] == q
        giou = generalized_box_iou(box_cxcywh_to_xyxy(out_boxes), box_cxcywh_to_xyxy(art))
        return self.lam_art * (self.cost_bbox * l1 + self.cost_giou * (-giou))
