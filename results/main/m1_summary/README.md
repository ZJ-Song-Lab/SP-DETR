# M1 基线实验总结 — RF-DETR-N/S × SSDD SAR 舰船检测

生成时间: 2026-11-03 | 数据来源: AutoDL RTX 3080 Ti 实例（2026-11-03 队列 11:40-14:17, fail=0）

## 1. 实验目的

建立论文主实验一的**基线**: RF-DETR Nano/Small 在 SSDD 上的六组完整训练
（nano/small×seed 7/13/23，报均值±方差），作为 N1-N4 创新模块
（伪影感知匹配 / SFRA / 类专属剪枝 / INT8 部署）改进幅度的对照基准。

## 2. 训练配置（与 2026-10-30 历史组严格一致）

resolution=512 | 有效批 16 = batch 8 × grad_accum 2 | lr = lr_encoder = 1e-4 |
EMA + 多尺度(per_batch) + expanded_scales | epochs≤100 | early stopping patience=25 |
官方 COCO 预训练权重（rfdetr 运行时 MD5 校验通过）| 类别=1（ship）

- 4 组重跑（nano/small × s13/s23）: 新实例完整训练，各组 69-100 epochs（早停或跑满）后取 best，每组 30-46 分钟
  （nano_s13: 99ep / nano_s23: 69ep / small_s13: 80ep / small_s23: 100ep 跑满，patience=25）
- 2 组补 eval（nano/small × s7）: 沿用 2026-10-30 旧实例跑满训练的幸存 best checkpoint

## 3. 结果（best_total checkpoint, COCO mAP）

| 组 | val mAP_50 | val mAP_50_95 | test mAP_50 | test mAP_50_95 | test F1 |
|---|---|---|---|---|---|
| nano_s13 | 0.9695 | 0.6623 | 0.9359 | 0.6238 | 0.9138 |
| nano_s23 | 0.9700 | 0.6602 | 0.9354 | 0.6227 | 0.9102 |
| small_s13 | 0.9672 | 0.6662 | 0.9349 | 0.6342 | 0.9314 |
| small_s23 | 0.9756 | 0.6699 | 0.9541 | 0.6424 | 0.9290 |
| nano_s7 | 0.9718 | 0.6627 | 0.9388 | 0.6228 | 0.9172 |
| small_s7 | 0.9769 | 0.6633 | 0.9405 | 0.6351 | 0.9155 |

按变体聚合（mean±std, n=3 seeds）:

| 变体 | val mAP_50_95 | test mAP_50_95 | test F1 |
|---|---|---|---|
| nano  | 0.6617±0.0014 | 0.6231±0.0006 | 0.9137±0.0035 |
| small | 0.6664±0.0033 | 0.6372±0.0045 | 0.9253±0.0086 |

要点:
- small 比 nano 稳定高约 +1.4pt test mAP_50_95，规模增益成立
- seed 间波动 nano ±0.001 / small ±0.005（test mAP_50_95），结果稳健
- 对比 COCO 预训练权重零样本直推 SAR（mAP_50_95 ≈ 0.03，M0-3 实测）→ 微调必要性明确

## 4. 本包内容与完整产物索引

| 文件 | 说明 |
|---|---|
| m1_summary.csv | 六组逐行指标 + 尾部聚合注释 |
| per_epoch/*.csv | 4 组重跑的逐 epoch 完整曲线（解析自训练日志; eval 会重写 metrics.csv 故以此为曲线源） |
| eval_results/*.json | 六组评估原始结果 |
| queue_m1.log | 队列执行全程记录 |

完整大产物（不在本包，位于 `D:\3-dinghuibianyuan\code\remote_artifacts\`）:
- `output_*/checkpoint_best_total.pth`（116-122MB/组，6 组）— 后续 ONNX 导出 / N2-N4 实验的起点权重
- `output_*/events.out.tfevents.*` — TensorBoard 原始曲线（与 per_epoch CSV 等价）
- `logs/*.log`（1.4-2MB/组）— 完整训练/eval 日志; `*.bakN` 为旧实例历史产物备份

## 5. 对论文观点的支撑性评估

**已支撑**:
1. 主实验一基线表（六组 + 均值±方差）完整可写入论文；
2. "RF-DETR 经微调可有效迁移到 SSDD SAR 舰船检测"（mAP_50≈0.94, mAP_50_95≈0.62-0.64）；
3. "small 相对 nano 有稳定精度增益" 与部署侧精度-算力权衡讨论；
4. 训练可复现性（参数契约 + 官方权重 MD5 + 完整日志/曲线留档）。

**尚不支撑（后续实验）**:
- N1（伪影合成/ACM）、N2（SFRA）、N3（剪枝）、N4（INT8）相对该基线的**改进主张**——
  需 M2+ 以本包 checkpoint 为对照跑消融/对比；
- HRSID 主实验二（数据未准备）;
- 板上端到端 mAP 对齐（E4，待用本包 best 权重导 ONNX→OM）。
