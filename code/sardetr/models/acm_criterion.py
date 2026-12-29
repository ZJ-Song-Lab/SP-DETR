"""ACM criterion：组合匹配下的检测损失 + PV 头 BCE 损失。

设计（SP-DETR 论文 3.6 节，最小闭环）：
    - 逐层（aux / enc / final）用 ``ArtefactConsistentMatcher.forward_acm`` 做
      [物理GT | 伪影辅助列] 联合匹配；
    - 检测损失（cls/L1/GIoU，代码路径与基线 ``SetCriterion`` 完全一致）只在
      物理匹配上计算——伪影匹配的 query 不作为任何物理 GT 的正样本
      （focal/IA-BCE 的背景项仍照常覆盖它们，天然抑制鬼影响应）；
    - PV 损失（λ2=1.0，键 ``loss_pv``）只对匹配上的 query 计算：物理 -> 0、
      伪影 -> 1，BCE(one-hot) 监督 ``model.pv_head``（仅最终解码层特征）。

退化：非训练态或 targets 无 ``artefact_boxes`` 键（valid/test、EMA 验证）时，
直接走父类 ``SetCriterion.forward``，与基线逐位一致。

实例化方式：不重新构造（避免构造参数漂移），而是
``copy.deepcopy(原 criterion)`` 后交换 ``__class__`` 并替换 matcher（见
``sardetr.training.acm_setup.install_acm``），因此本类不定义 ``__init__``。
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

from rfdetr.models.criterion import SetCriterion

from sardetr.models.pv_head import final_decoder_features


class ArtefactConsistentCriterion(SetCriterion):
    """ACM 损失：联合匹配 + 物理侧检测损失 + PV 头 BCE。

    额外实例属性（由 :meth:`bind_model` / install_acm 设置）：
        _acm_model: 绑定的 LWDETR（读 pv_head 与解码特征 stash）。
    ``loss_pv`` 的权重经 ``weight_dict["loss_pv"]`` 生效（RF-DETR
    training_step 统一乘 weight_dict）。

    绑定机制注意（曾因此翻车，勿改回普通赋值/类属性默认值）:
        1. 不能定义类属性 ``_acm_model = None`` 做默认值——nn.Module 的属性
           查找链是 实例``__dict__`` -> 类属性 -> ``nn.Module.__getattr__``（查
           ``_modules``）；普通赋值 ``self._acm_model = <LWDETR>`` 会被
           ``nn.Module.__setattr__`` 拦截注册进 ``_modules``（实例 ``__dict__``
           里没有），而类属性 None 在查找链中先于 ``__getattr__`` 命中，把
           注册的模型引用遮蔽成 None -> ``use_acm`` 恒为 False、静默回退基线；
        2. ``bind_model`` 因此用 ``object.__setattr__`` 把模型引用写进实例
           ``__dict__``（不注册为 criterion 子模块）：criterion 的 state_dict
           保持为空、Lightning checkpoint 不重复存整份模型权重；EMA 的
           ``AveragedModel(pl_module)`` 是单次 deepcopy，memo 保证副本的
           criterion 引用与副本 ``.model`` 指向同一对象。
    """

    def bind_model(self, detection_model) -> None:
        """绑定 LWDETR 实例（其 pv_head 与 transformer 特征 stash 供 PV 损失使用）。"""
        if getattr(detection_model, "pv_head", None) is None:
            raise ValueError("bind_model 需要先 attach_pv_head(detection_model)")
        object.__setattr__(self, "_acm_model", detection_model)

    @property
    def acm_active(self) -> bool:
        """ACM 路径激活条件：训练态 + 已绑定模型。"""
        model = getattr(self, "_acm_model", None)
        return self.training and isinstance(model, torch.nn.Module) and model is not None

    def forward(self, outputs, targets, num_boxes=None):
        acm_model = getattr(self, "_acm_model", None)
        use_acm = (
            self.training
            and isinstance(targets, (list, tuple))
            and len(targets) > 0
            and isinstance(targets[0], dict)
            and "artefact_boxes" in targets[0]
            and acm_model is not None
        )
        if not use_acm:
            return super().forward(outputs, targets, num_boxes)

        # ------------------------- ACM 路径 ------------------------- #
        group_detr = self.group_detr if self.training else 1
        num_boxes = (
            num_boxes if num_boxes is not None else self.num_boxes_for_targets(outputs, targets)
        )

        # 层顺序与父类一致：aux -> enc -> final
        matched_outputs: list[tuple[dict, str, int | None]] = []
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                matched_outputs.append((aux_outputs, f"_{i}", i))
        if "enc_outputs" in outputs:
            matched_outputs.append((outputs["enc_outputs"], "_enc", None))
        outputs_without_aux = {
            k: v for k, v in outputs.items() if k not in ("aux_outputs", "enc_outputs")
        }
        matched_outputs.append((outputs_without_aux, "", None))

        losses: dict[str, Tensor] = {}
        for layer_outputs, suffix, layer_id in matched_outputs:
            indices_phys, art_indices = self.matcher.forward_acm(
                layer_outputs, targets, group_detr=group_detr
            )
            loss_names_use_labels_and_boxes = {"labels", "boxes"} & set(self.losses)
            matched_targets = None
            if self._compile_batched_detection_losses or loss_names_use_labels_and_boxes:
                matched_targets = self._get_matched_targets(targets, indices_phys)

            layer_loss_dict: dict[str, Tensor] = {}
            for loss in self.losses:
                kwargs = {}
                if loss == "labels":
                    kwargs["log"] = layer_id is None  # 只在最终层记日志
                layer_loss_dict.update(
                    self.get_loss(
                        loss,
                        layer_outputs,
                        targets,
                        indices_phys,
                        num_boxes,
                        matched_targets=matched_targets,
                        **kwargs,
                    )
                )
            layer_loss_dict = {k + suffix: v for k, v in layer_loss_dict.items()}
            losses.update(layer_loss_dict)

            # PV 损失：仅最终解码层
            if layer_id is None:
                pv = self._loss_pv(indices_phys, art_indices)
                if pv is not None:
                    losses["loss_pv"] = pv
        return losses

    def _loss_pv(
        self,
        indices_phys: list[tuple[Tensor, Tensor]],
        art_indices: list[tuple[Tensor, Tensor]],
    ) -> Tensor | None:
        """PV 头 BCE：物理匹配 query -> 0，伪影匹配 query -> 1，只监督匹配上的 query。"""
        model = self._acm_model
        feats = final_decoder_features(model)  # [bs, Q_total, d]（最近一次 forward）
        pv_logits = model.pv_head(feats)  # [bs, Q_total, 2]

        parts_logits: list[Tensor] = []
        parts_labels: list[Tensor] = []
        for b, (src, _) in enumerate(indices_phys):
            if src.numel() > 0:
                parts_logits.append(pv_logits[b, src])
                parts_labels.append(
                    torch.zeros(src.shape[0], dtype=torch.long, device=src.device)
                )
        for b, (src, _) in enumerate(art_indices):
            if src.numel() > 0:
                parts_logits.append(pv_logits[b, src])
                parts_labels.append(
                    torch.ones(src.shape[0], dtype=torch.long, device=src.device)
                )
        if not parts_logits:
            return None

        logits = torch.cat(parts_logits, dim=0)
        labels = torch.cat(parts_labels, dim=0)
        # 索引张量（assign_many_bucketed 输出）在 CPU：onehot 只转 dtype 不转设备，
        # 须显式搬到 logits 的设备，否则 CUDA 训练时 BCE 报设备不匹配。
        onehot = F.one_hot(labels, num_classes=2).to(device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, onehot)
