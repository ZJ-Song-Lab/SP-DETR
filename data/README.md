# 数据、划分与评测协议

本目录说明 SP-DETR 实验使用的数据集、固定划分、伪影注入评测集与指标定义。**原始 SSDD、HRSID 图像不随本仓库分发**，请从各自官方发布渠道获取；仓库提供格式转换与伪影集生成脚本，保证划分和评测口径可复现。

## 1. 数据集与固定划分

| 数据集 | 用途 | 图像数 | 标注框数 | 说明 |
|---|---|---:|---:|---|
| SSDD | 训练/验证/测试 | 928 / 232 / 46 | 2041 / 546 / 172 | 固定划分；COCO 格式；仅 1 类 `ship` |
| HRSID | 域外零样本评测 | 200 | 611 | 固定 200 图子集；**不参与任何训练** |

- SSDD 划分在全部方法之间完全一致；外部检测器从各自 COCO 预训练权重开始，仅使用 SSDD train 微调，选择 val 上的最优权重后在 SSDD test 46 图评测。
- HRSID 结果均为零样本迁移，不是 HRSID 域内训练结果；不能与文献中 HRSID 域内训练数值直接横比。
- SSDD 测试集很小（46 图），远岸仅 1 图；区域级 far-offshore 结论只能作为单例展示，不作统计显著性外推。
- 原始数据获取后，使用 `code/prepare_dataset.py` 与 `code/prepare_hrsid.py` 转换为 RF-DETR 所需的 Roboflow/COCO 布局；脚本顶部 `SRC` / `DST` 为作者本地路径，复现时按本机修改。

## 2. 伪影评测集

`code/tools/make_ghost_evalset.py` 按固定随机种子生成 4 套评测集：

| 评测集 | 图像数 | 含注入伪影图像数 | 说明 |
|---|---:|---:|---|
| `ssdd_clean` | 46 | 0 | SSDD 干净 test，与 mAP 使用同一组图像 |
| `ssdd_inj` | 46 | 36 | 对 clean 图像注入方位模糊/旁瓣伪影；物理 GT 框保持不变 |
| `hrs200_clean` | 200 | 0 | HRSID 200 图干净零样本集 |
| `hrs200_inj` | 200 | 111 | HRSID 零样本注入集 |

伪影注入不改变物理舰船 GT，只增加已知位置/类型/源目标的伪影辅助标注 `artifacts.json`（xyxy 框）。注入概率与参数与论文 3.1 节、表 2 一致。

## 3. 近岸/远岸区域划分

统一使用 `land_cache_v2.json` 的 `land_frac`（图像中非海陆地区域占比）：

- `land_frac < 0.01`：远岸（offshore）；
- `0.01 ≤ land_frac ≤ 0.60`：近岸（nearshore）；
- `land_frac > 0.60`：重陆（land_heavy），**排除**，不作为近岸/远岸统计。

| 数据集 | 近岸 | 远岸 | 重陆（排除） |
|---|---:|---:|---:|
| SSDD | 42 | 1 | 3 |
| HRSID 200 | 80 | 114 | 6 |

区域指标（FPPI、开火率）在对应区域的 clean/injected 图像上按同一阈值计算，逐图数据保存在 `paper/figures/final_data/fig21_sota_regional_metrics.csv`。

## 4. 统一评测口径

### 4.1 mAP

- 数据：SSDD 46 图 test 官方 GT；
- 实现：`pycocotools` COCO bbox `COCOeval`，类别 `ship`；
- 读入预测的 `score ≥ 0.05`，`maxDets = 100`；
- 输出：`mAP50-95`、`AP50`，以及 COCO `AR@100` 等辅助值；
- 注意：mAP 是跨置信度阈值的排序/定位指标，**不衡量物理有效性或伪影角色**。

### 4.2 FPPI

- 推理：`conf_low = 0.001`，NMS `iou = 0.7`，`max_det = 300`（统一离线评测设置）；
- FPPI 工作点：`conf = 0.3`；
- TP 判定：IoU = 0.5，每张图的 GT 至多匹配一个预测；
- FPPI = 该工作点下所有图像 FP 总数 / 图像数；
- 数据集/区域统计覆盖 clean 与 injected 两种条件。

### 4.3 伪影开火率（firing rate）

- 工作点同样为 `conf = 0.3`；
- “开火”定义：某检测框与任一注入伪影区域 IoU ≥ 0.3，且与**所有物理 GT** 的 IoU < 0.5；
- 开火率 = 至少发生一次开火的注入伪影区域数 / 全部注入伪影区域数（按数据集汇总）。
- 实现见 `code/tools/fppi_eval.py` 与 `code/tools/ghost_attribution.py`；逐图/逐区域结果见 `results/main/` 与 `paper/figures/final_data/`。

### 4.4 为什么单独报告 FPPI/开火率

在 SAR 舰船检测的实际业务中，单幅图像的虚警可能触发人工复核或下游处置；伪影（方位模糊鬼影、旁瓣）与真实舰船具有相似的几何/强度外观，但物理上不是独立目标。FPPI/开火率衡量的是“在固定部署工作点下，是否会把伪影当作舰船报告”，与 mAP 衡量的“发现与定位能力”互补。SP-DETR 的收益主要落在前者：SSDD 注入集 FPPI 从宿主 2.022 降至 0.413，开火率从 13.61% 降至 2.37%，但整体 mAP 并非最高（D-FINE-S 0.6785 > SP-DETR-N 0.6368）。

## 5. 输入分辨率与公平性说明

- SP-DETR-N 与宿主 RF-DETR-N 使用 **512** 输入（宿主原生分辨率与板上部署约束）；
- 外部基线 YOLO/RT-DETR-l/D-FINE-S 主要使用 **640**；
- 为检验分辨率因素，额外训练并评测 RT-DETR-l **512** 同分辨率对照：test mAP 0.6220，低于 SP-DETR-N 0.6368，且注入集 FPPI 3.761 高于 640 版 3.174；
- **尚未运行 D-FINE-S 的 512 输入实验**，因此“同分辨率下对所有外部模型最优”不作声明；当前严格结论只对 RT-DETR-l（512）对照成立。YOLO 系列、RT-DETR-l 640 与 D-FINE-S 640 均按原协议报告，不删除任何更高精度基线。

## 6. 复现数据清单

- SOTA 主表：`results/sota/sota_comparison.csv`、`sota_comparison.json`、`sota_comparison.md`；
- 协议校验：`results/sota/protocol.json`（含 split、COCO GT SHA256、权重来源、外部评测环境）；
- 逐外部基线：`results/sota/<run>/run_config.json`、`args.yaml`、`results.csv`、`eval/summary.json`、`eval/fppi/`、`eval/attr/`、训练日志、`server_results_manifest.json`；
- 主实验：`results/main/m1_summary/m1_summary.csv`、`results/main/fppi_acm/`、`results/main/eval_acm/`、`results/main/remote_artifacts_eval_acm/`；
- 图表源数据：`paper/figures/final_data/*.csv` 与 `*.json`（包含输入来源与输出 SHA256 的 manifest）。

原始图像、模型权重与 `coco_results*.json` 全量预测量不包含在本仓库中；可按根 README 第 6 节用脚本重新生成。
