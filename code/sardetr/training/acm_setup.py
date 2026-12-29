"""ACM 一键装配：PV 头挂载 + criterion/matcher 交换 + 训练集注入 patch。

不重写 RF-DETR 源码，全部通过实例属性/monkeypatch 完成：

    1. ``attach_pv_head(model_module.model)``：LWDETR 上挂 ``pv_head``（Linear,
       进 checkpoint）+ transformer 前向 hook（stash 解码特征）；
    2. criterion 交换：``copy.deepcopy`` 原 SetCriterion 后交换 ``__class__``
       为 ``ArtefactConsistentCriterion``（避免构造参数漂移），matcher 同法换成
       ``ArtefactConsistentMatcher``（代价权重与基线一致），``weight_dict``
       增加 ``loss_pv``；
    3. ``patch_dataset_builder``：train split 数据集注入包装。

须在 ``trainer.fit`` 之前调用（criterion 交换影响 training_step；
build_dataset patch 需在 datamodule.setup 之前生效）。
"""

from __future__ import annotations

import copy

from sardetr.data.acm_inject import patch_dataset_builder
from sardetr.models.acm import ArtefactConsistentMatcher
from sardetr.models.acm_criterion import ArtefactConsistentCriterion
from sardetr.models.pv_head import attach_pv_head


def install_acm(
    model_module,
    *,
    lam_art: float = 1.0,
    pv_weight: float = 1.0,
    inject_prob: float = 0.5,
    inject_seed: int = 42,
    drop_artefact_labels: bool = False,
):
    """把 ACM 组件装配到已构建的 ``RFDETRModelModule`` 上。

    Args:
        model_module: ``RFDETRModelModule(model_config, train_config)`` 实例。
        lam_art: 伪影辅助列代价乘子（1.0 = 严格只用框代价）。
        pv_weight: PV 损失权重（写入 weight_dict["loss_pv"]，论文 λ2）。
        inject_prob: 每张训练图的注入概率 p。
        inject_seed: 注入 RNG 种子（主进程/冒烟；worker 内自动重播种）。
        drop_artefact_labels: inject-only 消融——注入图像但伪影标签置空
            （联合匹配空伪影列 = 基线匹配，伪影仅作背景负样本）。

    Returns:
        装配后的 ``ArtefactConsistentCriterion``。
    """
    detection_model = model_module.model
    attach_pv_head(detection_model)

    # ---- matcher 交换（deepcopy 保留全部代价权重，仅换类 + 松弛参数）----
    acm_matcher = copy.deepcopy(model_module.criterion.matcher)
    acm_matcher.__class__ = ArtefactConsistentMatcher
    acm_matcher.lam_art = float(lam_art)

    # ---- criterion 交换 ----
    acm_criterion = copy.deepcopy(model_module.criterion)
    acm_criterion.__class__ = ArtefactConsistentCriterion
    acm_criterion.matcher = acm_matcher
    weight_dict = dict(model_module.criterion.weight_dict)
    weight_dict["loss_pv"] = float(pv_weight)
    acm_criterion.weight_dict = weight_dict
    acm_criterion.bind_model(detection_model)
    model_module.criterion = acm_criterion

    # ---- 训练集注入 ----
    patch_dataset_builder(inject_prob=inject_prob, seed=inject_seed,
                          drop_artefact_labels=drop_artefact_labels)
    return acm_criterion
