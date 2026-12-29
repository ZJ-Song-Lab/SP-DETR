"""sardetr —— SP-DETR 论文实验包（基于 RF-DETR 的 SAR 舰船检测）。

模块地图:
    data.artifact_synth   N1 物理标定伪影合成注入（方位模糊鬼影 / 旁瓣星芒 / 散斑）
    data.ssdd_coco        Official-SSDD → COCO 转换（含官方 split 与下载说明）
    models.acm            N1 伪影感知匹配 Artefact-Consistent Matching（接口，M0 后接入）
    models.sfra           N2 免采样规则网格解码注意力 + 等价性自检
    pruning.dcsp          N3 检测感知类专属剪枝（接口骨架）
    deploy.quant          N4 INT8-PTQ 等部署量化辅助
    utils                 公共工具（随机种子 / 陆岸评分 / COCO 读取等）

许可证: 本包基于 RF-DETR(Apache-2.0) 构建，整体以 Apache-2.0 发布（见仓库 LICENSE 声明）。
"""

__version__ = "0.1.0"
