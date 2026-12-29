"""PV head（物理有效性头）：ACM 最小闭环的推理侧组件。

设计（论文 3.6 节 λ2 项）：
    - 对 LWDETR 最终解码层输出的每个 query 特征 ``hs[-1]``（[bs, num_queries, d_model]）
      接一个 ``nn.Linear(d_model, 2)``，二分类 BCE 监督：物理目标 query → 0，伪影 query → 1。
    - 头挂在 ``model.pv_head``（LWDETR 的注册子模块），因此参数自动进入
      ``model_module.model.state_dict()``，随 RF-DETR 的 BestModelCallback /
      Lightning checkpoint 一并保存（键名 ``pv_head.weight`` / ``pv_head.bias``）。

获取 ``hs`` 的方式（不改 RF-DETR 源码）：
    LWDETR.forward 内部 ``transformer_outputs = self.transformer(...)``，其中
    ``transformer_outputs[0]`` 即各解码层的 hidden states。在 ``model.transformer``
    上注册一个无闭包捕获的前向 hook，把输出 stash 到 transformer 实例属性上，
    供 criterion（训练）与 eval 脚本（推理）按需读取。hook 是纯函数，深拷贝
    （EMA 的 AveragedModel）后仍落在各自实例上，不会串写。

已知限制（记录，不解决）：ONNX 导出路径不认识 pv_head 的额外输出，导出前需
剥离（见任务约束"只指出，不用解决"）。
"""

from __future__ import annotations

import torch
from torch import nn

#: transformer 实例上 stash 最终解码 hidden states 的属性名。
HS_STASH_ATTR = "_sardetr_hs"


def _capture_decoder_hs(module: nn.Module, args, output) -> None:
    """Forward hook：把 transformer 输出 tuple 的第一个元素（hs）stash 到模块实例上。

    纯函数、无闭包捕获：在哪个实例上触发就写在哪个实例上，EMA 深拷贝安全。
    """
    if not isinstance(output, tuple) or len(output) == 0:
        return
    hs = output[0]
    if torch.is_tensor(hs):
        setattr(module, HS_STASH_ATTR, hs)


def attach_pv_head(detection_model: nn.Module) -> nn.Linear:
    """在 LWDETR 实例上挂 PV head + 解码特征捕获 hook（幂等）。

    Args:
        detection_model: ``RFDETRModelModule.model``（LWDETR 实例），不是外层 RFDETR 包装。

    Returns:
        挂载的 ``nn.Linear(d_model, 2)``。
    """
    existing = getattr(detection_model, "pv_head", None)
    if isinstance(existing, nn.Linear):
        return existing
    # d_model 从 class_embed 的 in_features 反查（LWDETR: nn.Linear(hidden_dim, num_classes)）
    d_model = int(detection_model.class_embed.weight.shape[1])
    pv_head = nn.Linear(d_model, 2)
    detection_model.pv_head = pv_head  # 注册为子模块 -> 进 state_dict/checkpoint
    detection_model.transformer.register_forward_hook(_capture_decoder_hs)
    return pv_head


def final_decoder_features(detection_model: nn.Module) -> torch.Tensor:
    """读取最近一次 forward stash 的最终解码层特征 [bs, num_queries, d_model]。"""
    hs = getattr(detection_model.transformer, HS_STASH_ATTR, None)
    if hs is None:
        raise RuntimeError(
            "PV 特征不可用：transformer 尚未 forward（hook 未安装或模型未前向）。"
        )
    return hs[-1]


def compute_pv_logits(detection_model: nn.Module) -> torch.Tensor:
    """计算最近一次 forward 的 PV logits [bs, num_queries, 2]（带梯度，供训练用）。"""
    feats = final_decoder_features(detection_model)
    return detection_model.pv_head(feats)


def pv_artefact_prob(detection_model: nn.Module) -> torch.Tensor:
    """最近一次 forward 每个 query 的伪影概率 [bs, num_queries]（推理用）。"""
    with torch.no_grad():
        logits = compute_pv_logits(detection_model)
    return torch.sigmoid(logits[..., 1])
