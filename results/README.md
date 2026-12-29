# 结果数据说明

本目录包含论文主表与图表所依赖的**已保存评测产物摘要**，所有数值均来自真实训练后的离线评测，不使用手填或推算数值。

## 1. `results/sota/`：11 模型同协议对比

`results/sota/sota_comparison.csv` 是论文表 1d 的直接来源；同内容另有 `.json` 与 `.md` 版本。列含义：

| 列名 | 含义 |
|---|---|
| `method` | 方法显示名（Host、SP-DETR-N、YOLO11n、YOLOv8s、YOLO11s、YOLO26s、YOLOv12s、YOLOv13s、RT-DETR-l、D-FINE-S、RT-DETR-l (512)） |
| `run_name` | 对应 `code/runs/sota/<run_name>/` 目录名 |
| `family` | `DETR` 或 `YOLO` |
| `params_m` | 参数量（百万，统一统计） |
| `input_size` | 图像输入分辨率 |
| `imgsz` | 推理/评测尺寸 |
| `test_map50_95` | SSDD 46 图 test 的 COCO mAP50-95 |
| `test_ap50` | SSDD test AP50 |
| `ssdd_fppi_clean` / `ssdd_fppi_inj` | SSDD clean / injected 评测集 FPPI（conf=0.3） |
| `hrsid_fppi_clean` / `hrsid_fppi_inj` | HRSID 200 图零样本 clean / injected FPPI |
| `ssdd_fire_rate` / `hrsid_fire_rate` | 伪影开火率（比例；百分数见论文表） |

`protocol.json` 记录固定数据划分、COCO GT 文件哈希、COCO 预训练权重来源、统一评测参数（`conf_low=0.001`、`iou=0.7`、`max_det=300`、`conf=0.3`）以及外部协议审计环境。

### 逐基线目录

`results/sota/<run_name>/` 保存：

- `run_config.json`（或 `args.yaml`）：训练/评测配置，包括 seed、epochs、batch、imgsz、数据路径、模型来源、权重 SHA256（若有）；
- `results.csv` / 训练日志：逐 epoch 训练记录（YOLO 系列）；
- `eval/summary.json`：统一离线评测的 mAP/FPPI/开火率摘要；
- `eval/fppi/`：各 clean/injected 数据集的逐图 CSV 与 summary；
- `eval/attr/`（若评测时生成）：伪影归因逐图结果（TP/FP、命中伪影、开火标志等）；
- `server_results_manifest.json`（若已归档）：服务器端产物逐文件 SHA256（用于确认数据完整性）。部分早期运行（例如 RT-DETR-l 640 与早期 YOLO）未保存独立 attr/fppi 目录或 manifest，其指标汇总在 `eval/summary.json` 中，不影响主表数值。

**未包含**：`weights/*.pt`、`*.pth`、`coco_results*.json`（全量逐框预测）。这些文件体积较大，且可由脚本按配置重建；引用结果时请使用 `eval/summary.json` 与 `sota_comparison.csv`。

> 注意：`sota_comparison.csv` 含 11 行；`results/sota/` 下只有 9 个外部基线目录，是因为 **Host 与 SP-DETR-N 的主实验产物位于 `results/main/`**（`m1_summary`、`eval_acm`、`fppi_acm`、`remote_artifacts_eval_acm`）。两者均来自同一套统一评测口径。

## 2. `results/main/`：SP-DETR-N、宿主、多种子与消融

- `m1_summary/m1_summary.csv`：seed 13 主实验与宿主的核心指标汇总（mAP、FPPI、开火率等）；
- `eval_acm/`：主实验与消融的评测摘要/归因（`attr_*`、`main_summary.json` 等）；
- `remote_artifacts_eval_acm/`：服务器侧归档的主实验与消融归因摘要；
- `fppi_acm/`：主实验、多种子与消融在各 clean/injected 数据集上的 FPPI 逐图 CSV 和 `summary.json`。

这些文件支持论文表 1a–1c、多种子表与消融表、图 7–10；论文 §4.9 如实记录了：

- seed 13 相对宿主 mAP 0.6208→0.6368（+1.6 pp），注入 FPPI 2.022→0.413，开火率 13.61%→2.37%；
- 三种子平均 SP 0.619 vs 宿主 0.618（+0.06 pp），逐种子 +1.6 / −0.9 / −0.5 pp；
- `injonly` 已解释大部分虚警收益（开火率 13.6%→4.7%，FPPI 2.022→0.565），完整方法的增量来自 ACM/PV 训练监督；
- seed 13 下禁用 PV 推理乘子的 FPPI 同为 0.413/0.185，未带来额外 FPPI 收益，且 SSDD mAP 0.640 vs 抑制口径 0.637；不把 PV 推理乘子作为独立收益来源。

## 3. `paper/figures/final_data/`：图表源数据与校验

| 文件 | 对应图表 |
|---|---|
| `fig04_offset_distribution.csv` | 图 4 伪影偏移分布 |
| `fig05_protocol_baseline_map.csv` | 图 5(e) 同协议精度对照 |
| `fig05_protocol_baseline_fppi_firing.csv` | 图 5(f) 同协议 FPPI/开火率对照 |
| `fig05_external_baselines.csv` | 图 5 外部基线对照数值 |
| `fig07_cross_domain_overall.csv` / `fig07_cross_domain_regions.csv` | 图 7 跨域/零样本结果 |
| `fig08_fppi_recall_points.csv` | 图 8 FPPI–Recall 曲线点 |
| `fig09_gain_decomposition.csv` | 图 9 域内/跨域增益分解 |
| `fig10_core_ablation.csv` / `fig10_lambda_sensitivity.csv` | 图 10 核心消融与 lambda 敏感性 |
| `fig11_firing_by_type.csv` | 图 11 按伪影类型的开火率 |
| `fig18_19_sota_representative_cases.csv` | 图 18–19 代表案例指标 |
| `fig18_22_manifest.json` | 图 18–22 输入/输出 SHA256 |
| `fig20_sota_heatmap_panels.csv` | 图 20 检测置信度热图面板数据 |
| `fig21_sota_regional_metrics.csv` | 图 21 区域 FPPI/开火率矩阵 |
| `fig22_sota_spatial_fp_summary.csv` | 图 22 HRSID 空间 FP 摘要 |
| `manifest.json` | 其他最终图输入/输出 SHA256 |

## 4. 校验与复算

所有汇总表与图表数据均可从仓库内 CSV/JSON 重新读取；`code/sota/compile_sota.py` 可从各 run 的 `eval/summary.json` 重建 `sota_comparison.csv`。完整重训脚本见根目录 README 第 6 节，图表生成脚本见 `paper/figures/`。
