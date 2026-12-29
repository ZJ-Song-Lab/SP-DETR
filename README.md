# SP-DETR：物理角色学习驱动的 SAR 抗伪影低虚警舰船检测

**SP-DETR: Physical-Role-Aware SAR Ship Detection with Artifact-Consistent Matching (ACM) and Physical-Validity Head (PV-head)**

[论文正文（中文稿）](paper/04-论文正文.md) · [结果数据索引](results/README.md) · [数据与评测协议](data/README.md)

> **重要结论与定位（请先阅读）**
>
> 本项目不宣称“整体检测精度全面 SOTA”。在 SSDD 46 图 test 的 11 个同协议模型中，**D-FINE-S 的 test mAP50-95 最高（0.6785）**，**RT-DETR-l（640）次之（0.6501）**，SP-DETR-N 为 **0.6368（第 3）**。
>
> SP-DETR-N 的贡献集中在 **SAR 成像伪影相关的低虚警能力**：在全部 11 个模型中取得最低的 SSDD/HRSID clean 与 injected FPPI，以及最低的伪影开火率（2.37%/2.08%）。在输入分辨率对齐的 512 对照中，SP-DETR-N（0.6368）高于 RT-DETR-l（512）的 0.6220。
>
> 因此本文的准确表述是：**在精度处于第一梯队的前提下，将 SAR 伪影诱导的虚警与开火率压到同协议最低**，而不是所有精度指标第一。多种子结果也如实保留：SP-DETR-N 三种子平均 mAP 为 0.619，宿主为 0.618，平均仅差 +0.06 pp；seed 13 的 +1.6 pp 不外推为稳定平均优势。

---

## 1. 仓库内容

```text
SP-DETR/
├── README.md                          # 本文件：环境、协议、完整复现命令、结果说明
├── requirements.txt                   # 核心 Python 依赖（另有各检测器上游依赖说明）
├── code/
│   ├── sardetr/                       # SP-DETR 核心实现（ACM/PV-head/增强 RF-DETR）
│   ├── remote/                        # 主实验与多种子训练脚本（train_acm.py 等）
│   ├── sota/                          # 外部基线训练、统一评测、汇总与 D-FINE 配置
│   ├── tools/                         # FPPI、开火率、伪影注入、COCO/ONNX 等工具
│   ├── configs/                       # 数据与实验配置
│   ├── atlas/                         # 昇腾 310B 部署/量化相关脚本
│   ├── docs/                          # 部署排查与开发记录
│   ├── prepare_dataset.py             # SSDD -> Roboflow/COCO 布局转换
│   ├── prepare_hrsid.py               # HRSID -> Roboflow/COCO 布局转换
│   ├── run_train.py / run_upload.py   # 远程服务器编排入口
│   └── *.py / *.ps1                   # 结果汇总、绘图与本地执行脚本
├── results/
│   ├── sota/                          # 11 模型主表与 9 个外部基线逐项结果
│   │   ├── sota_comparison.csv        # 论文表 1d 原始汇总表
│   │   ├── sota_comparison.json/.md   # 同内容机器/可读版本
│   │   ├── protocol.json              # 数据划分、权重与评测口径校验信息
│   │   ├── dfine_s_s13/               # D-FINE-S：config、日志、eval/summary.json、FPPI、归因
│   │   ├── rtdetr_l_s13/              # RT-DETR-l (640)
│   │   ├── rtdetr_l_s13_512/          # RT-DETR-l (512 分辨率公平对照)
│   │   └── yolo*/                     # 6 个 YOLO 基线（结果摘要、配置、日志）
│   └── main/                          # SP-DETR-N 与宿主的多种子、消融、FPPI/归因摘要
├── data/
│   └── README.md                      # 数据集、划分、注入集、指标定义（原始图像不随仓库分发）
└── paper/
    ├── 04-论文正文.md                  # 论文正文（含 4.10 代码与数据可用性章节）
    └── figures/
        ├── final/                     # 图 1–22 的 PNG 与 PDF
        ├── final_data/                # 各图对应的 CSV/JSON 与 SHA256 manifest
        ├── generate_final_figures.py  # 图 1–11 等主图生成脚本
        ├── generate_sota_real_sar_figures.py # 图 18–22 SOTA 对比与热图生成脚本
        └── real_sar_figures/          # 图 12–17 真实 SAR 案例数据与生成脚本
```

**未上传的大文件**：原始 SSDD/HRSID 图像、训练权重（`.pt`/`.pth`/`.onnx`）与全量 `coco_results*.json` 预测文件因体积/许可原因不随 GitHub 分发；仓库保留生成脚本、配置、日志、摘要、逐图 CSV 与 SHA256 清单，可按第 4 节重建并校验。

---

## 2. 核心结果（与论文表 1d 一致）

数据来自 [`results/sota/sota_comparison.csv`](results/sota/sota_comparison.csv)，SSDD 固定 test 46 图。表中同时列出精度与伪影虚警指标，**不隐藏任何更高精度基线**。

| Method | Family | Params (M) | Input | Test mAP50:95 | Test AP50 | SSDD FPPI clean/inj | HRSID FPPI clean/inj | Firing % SSDD/HRSID |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Host (RF-DETR-N) | DETR (host) | 30.30 | 512 | 0.6208 | 0.9336 | 0.391/2.022 | 0.170/1.145 | 13.61/19.09 |
| **SP-DETR-N (PV)** | DETR (ours) | 30.30 | 512 | 0.6368 | 0.9322 | **0.370/0.413** | **0.140/0.185** | **2.37/2.08** |
| YOLO11n | YOLO | 2.60 | 640 | 0.6084 | 0.9277 | 0.522/1.870 | 0.200/1.245 | 13.02/18.15 |
| YOLOv8s | YOLO | 11.14 | 640 | 0.6038 | 0.9454 | 0.457/2.022 | 0.145/1.175 | 14.79/18.15 |
| YOLO11s | YOLO | 9.43 | 640 | 0.6064 | 0.9298 | 0.457/2.109 | 0.210/1.080 | 15.98/17.58 |
| YOLO26s | YOLO | 9.95 | 640 | 0.6194 | 0.9507 | 0.500/2.043 | 0.195/1.215 | 14.20/17.58 |
| YOLOv12s | YOLO | 9.25 | 640 | 0.5905 | 0.9066 | 0.543/1.826 | 0.320/1.360 | 14.20/18.34 |
| YOLOv13s | YOLO | 9.55 | 640 | 0.5657 | 0.9238 | 0.457/1.870 | 0.235/1.400 | 11.24/18.71 |
| RT-DETR-l | DETR | 32.81 | 640 | 0.6501 | 0.9434 | 0.826/3.174 | 0.390/1.410 | 15.38/17.77 |
| **D-FINE-S** | DETR | 10.22 | 640 | **0.6785** | **0.9676** | 0.957/3.239 | 0.445/1.490 | 18.34/21.17 |
| RT-DETR-l (512) | DETR | 32.81 | 512 | 0.6220 | 0.9321 | 1.370/3.761 | 0.535/1.660 | 15.98/18.90 |

**主结论（如实）**

- **整体精度**：D-FINE-S（0.6785）> RT-DETR-l 640（0.6501）> SP-DETR-N（0.6368）；SP-DETR-N 排名第 3。AP50 上 SP-DETR-N（0.9322）也低于 D-FINE-S、YOLO26s、YOLOv8s、RT-DETR-l（640）和宿主。
- **512 同分辨率对照**：SP-DETR-N 0.6368 > RT-DETR-l（512）0.6220；但 D-FINE-S 的 512 对照尚未运行，因此严格结论只对已做对照的 RT-DETR-l（512）成立。
- **抗伪影虚警**：SP-DETR-N 的 SSDD/HRSID clean 与 injected FPPI、SSDD/HRSID 开火率均为全部 11 个模型中最低；四个近岸/远岸区域的注入集 FPPI 与开火率也全部最低。
- **多种子**：seed 13 相对宿主 mAP +1.6 pp；但三种子平均 0.619 vs 0.618（+0.06 pp，2/3 种子低于宿主）。鲁棒性指标跨种子一致，精度增益不做跨种子外推。
- **边界**：HRSID 为 200 图零样本子集而非域内训练；SSDD 远岸仅 1 图；尚未复现 DSF-DETR/DEIMv2/RT-DETRv2 等更多方法，也未取得 SP-DETR-N 板上精度。

### 可视化图

| 内容 | 文件 |
|---|---|
| 同协议基线与外部检测器对比（6 面板，11 模型） | [fig05_protocol_baseline_comparison.png](paper/figures/final/fig05_protocol_baseline_comparison.png) |
| 真实 SAR clean 代表案例（4 场景） | [fig18_real_sar_sota_clean.png](paper/figures/final/fig18_real_sar_sota_clean.png) |
| 真实 SAR injected 代表案例（4 场景） | [fig19_real_sar_sota_injected.png](paper/figures/final/fig19_real_sar_sota_injected.png) |
| 检测置信度密度热图（4 方法） | [fig20_sota_detection_heatmaps.png](paper/figures/final/fig20_sota_detection_heatmaps.png) |
| 11 方法区域 FPPI 与开火率热图 | [fig21_sota_regional_performance_heatmaps.png](paper/figures/final/fig21_sota_regional_performance_heatmaps.png) |
| HRSID 空间 FP 中心热图 | [fig22_sota_spatial_fp_heatmaps.png](paper/figures/final/fig22_sota_spatial_fp_heatmaps.png) |

![Figure 5](paper/figures/final/fig05_protocol_baseline_comparison.png)

---

## 3. 方法概览

SP-DETR 的贡献不是更强的通用检测骨干，而是 **SAR 观测的物理角色学习**：

1. **三角色集合预测**：将传统“物理目标—背景”监督扩展为“物理目标—成像复制体—背景”；伪影不是无边框的普通背景，而是有确定位置、类型和源目标的辅助监督列。
2. **ACM（Artifact-Consistent Matching）**：训练时以概率 $p=0.5$ 向训练图注入方位模糊鬼影与轴向旁瓣（物理参数可控）；在 `[物理 GT | 伪影辅助列]` 的联合代价矩阵上做角色增广的一对一匈牙利匹配。物理列使用 `cls + bbox + GIoU` 代价，伪影辅助列只使用框代价，避免把复制体当成新的舰船类别。
3. **PV-head（Physical-Validity Head）**：将“类别/外观像船”的响应 $s_i$ 与“是否为独立物理目标”的物理有效性 $p^{art}_i$ 解耦；推理分数为
   $$s'_i = s_i(1 - p^{art}_i).$$
   它控制的是“是否报告”的工作点，而不是重新训练一个更强的舰船分类器。
4. **部署侧扩展**：SFRA（规则网格注意力改写，规避 NPU 可变形采样）、DCSP（检测感知类专属剪枝）与物理触发自适应查询；对应代码在 `code/sardetr/`、`code/atlas/`、`code/tools/`，部署边界见论文 4.7 与 4.9 节。

**为什么 FPPI/开火率下降不等于 mAP 上升**：mAP 在干净 test 上对所有置信度阈值积分，衡量排序与定位；FPPI/开火率是在固定工作点 `conf=0.3` 下统计的伪影虚警负载。模型主要通过压低伪影/临界候选的报告得分来减少误触发，并不增加新的舰船特征或小目标召回能力，因此 mAP 可能持平甚至略降（HRSID 零样本召回代理 −4.1 pp）。详细分析见论文 4.9 节与 README 第 7 节。

---

## 4. 环境与依赖

### 4.1 实测环境

- 训练/评测：Windows 服务器 + NVIDIA RTX 3080 Ti 12 GB（外部基线早期协议审计在 RTX 3050 4 GB 上完成；`results/sota/protocol.json` 记录本地审计环境为 Python 3.12.10、torch 2.5.1+cu121、ultralytics 8.4.189、numpy 2.5.3、matplotlib 3.11.1）。
- 依赖安装（核心）：

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

- **SP-DETR 宿主依赖**：上游 [Roboflow RF-DETR](https://github.com/roboflow/rf-detr)（本项目在 `background/RF-DETR` 快照上开发，未随仓库分发）：

```bash
git clone https://github.com/roboflow/rf-detr.git external/RF-DETR
pip install -e external/RF-DETR[train]
```

- **外部基线依赖**：
  - YOLO11n / YOLOv8s / YOLO11s / YOLO26s / RT-DETR-l：`ultralytics==8.4.189`；
  - YOLOv12s / YOLOv13s：ultralytics 兼容版本与官方权重（完整运行脚本见 `code/sota/run_yolo12s_task.ps1`、`run_yolov13s_task.ps1`）；
  - D-FINE-S：官方 [Peterande/D-FINE](https://github.com/Peterande/D-FINE)，依赖见上游仓库；评测需 `faster-coco-eval`、`pycocotools`、`scipy`、`tensorboard`、`loguru`。本仓库的 `code/sota/eval_dfine_sota.py` 已规避 `faster_coco_eval` 对 `torchvision COCO` 的 monkeypatch 冲突。

> 服务器安装依赖时不要把 `torch==2.5.1+cu121` 升级；D-FINE 的额外包建议查清依赖后再安装。

### 4.2 D-FINE-S 兼容性说明

D-FINE-S 使用官方仓库 + 官方 COCO 权重 `dfine_s_coco.pth`，在 SSDD 928/232/46 上微调 100 epochs。仓库附带两个本实验使用的配置：

- `code/sota/dfine_configs/dfine_hgnetv2_s_ssdd.yml`（100 epochs、total_batch_size 8、val batch 16、lr backbone 2e-4/head 4e-4、HGNetv2-B0、DFINE layers 3）
- `code/sota/dfine_configs/ssdd_detection.yml`（单类 ship，指向 SSDD COCO 格式标注）

对上游 D-FINE 需做两处小兼容处理（不改变模型结构）：

1. `src/misc/profiler_utils.py`：去掉 `calflops`/`transformers` 依赖，仅返回参数量；
2. `src/data/dataset/coco_dataset.py`：在 torchvision 导入前调用 `faster_coco_eval.init_as_pycocotools()`，并令 `torchvision.datasets.coco.COCO` 指向其 `COCO` 实现，以兼容 `faster-coco-eval 1.8.1` 的 `getAnns` 接口。

---

## 5. 数据与评测口径

详细的数据文件、划分和指标定义见 [`data/README.md`](data/README.md)。

- **SSDD 固定划分**：train 928 图 / 2041 框，valid 232 图 / 546 框，test 46 图 / 172 框；COCO 标注。
- **HRSID 零样本子集**：200 图 / 611 框；训练只用 SSDD，HRSID 不参与训练，仅作域外零样本评测。
- **伪影评测集**：`ssdd_clean`（46 图）、`ssdd_inj`（46 图，36 图含注入伪影）、`hrs200_clean`（200 图）、`hrs200_inj`（200 图，111 图含注入伪影）；注入不改变物理 GT 框。
- **区域划分**：统一使用 `land_cache_v2.json`；`land_frac < 0.01` 为远岸，`0.01 ≤ land_frac ≤ 0.60` 为近岸，`> 0.60` 为重陆并排除。SSDD 为 42 近岸 / 1 远岸 / 3 重陆，HRSID 为 80 / 114 / 6。
- **评测指标**：
  - mAP50-95 / AP50：`pycocotools` COCO bbox 评测，官方 test GT，`score≥0.05`，`maxDets=100`；
  - FPPI：`conf=0.3`，TP 判定 IoU=0.5，统计每图平均 FP 数；
  - 开火率：`conf=0.3`，检测框与注入伪影区域 IoU≥0.3，且与所有物理 GT 的 IoU<0.5 的比例；
  - 推理低阈值 `conf_low=0.001`，`iou=0.7`，`max_det=300`（与 `results/sota/protocol.json` 一致）。

---

## 6. 逐步复现

以下命令以仓库根目录为工作目录；Windows 下可将 `python` 换为虚拟环境解释器，`.ps1` 脚本可直接在 PowerShell 运行（脚本内 `<server-user>`/`<server-ip>` 为脱敏占位符，运行前按本机路径调整）。

### 6.1 数据准备

1. 从官方来源获取 SSDD 与 HRSID 原始数据（本仓库不重新分发原始图像）。
2. 转换为 RF-DETR Roboflow/COCO 布局（按 `prepare_dataset.py` / `prepare_hrsid.py` 顶部的 `SRC`/`DST` 改为本机路径）：

```bash
python code/prepare_dataset.py --no-pack      # SSDD -> code/dataset_ssdd
python code/prepare_hrsid.py                  # HRSID -> code/dataset_hrsid
```

3. 生成 YOLO 布局与伪影评测集：

```bash
python code/sota/prepare_yolo_dataset.py      # SSDD -> code/dataset_ssdd_yolo（YOLO 训练用）
python code/tools/make_ghost_evalset.py --sets ssdd hrs --hrs_n 200 --seed 0
```

4. 为 D-FINE 准备 COCO 格式标注（放到 `code/dataset_ssdd/train_ann.json`、`val_ann.json`、`test_ann.json`，可由 `dataset_ssdd/{train,valid,test}/_annotations.coco.json` 复制/重命名），并检查 `code/sota/dfine_configs/ssdd_detection.yml` 中的 `img_folder`/`ann_file` 路径。

### 6.2 SP-DETR-N 与宿主训练/消融

`train_acm.py` 默认使用论文 M1 配方：RFDETR-Nano、resolution=512、有效批 8×2=16、lr=1e-4、lr_encoder=1e-4、100 epochs、early stopping patience=25、`use_ema=True`、多尺度开启、seed=13。

```bash
export PYTHONPATH=code:$PYTHONPATH

# 宿主基线（RF-DETR-Nano，关闭 ACM）
python code/remote/train_acm.py \
  --dataset_dir code/dataset_ssdd --output_dir code/runs/base_nano_s13 \
  --variant nano --resolution 512 --epochs 100 --batch_size 8 --grad_accum_steps 2 \
  --lr 1e-4 --lr_encoder 1e-4 --seed 13 --early_stopping_patience 25 --no-acm

# SP-DETR-N（seed 13；多种子改 --seed 23 / 7 与 --output_dir）
python code/remote/train_acm.py \
  --dataset_dir code/dataset_ssdd --output_dir code/runs/acm_nano_s13 \
  --variant nano --resolution 512 --epochs 100 --batch_size 8 --grad_accum_steps 2 \
  --lr 1e-4 --lr_encoder 1e-4 --seed 13 --early_stopping_patience 25 \
  --acm --acm_inject_prob 0.5 --acm_lam_art 1.0 --acm_pv_weight 1.0

# 消融：注入但不加伪影匹配列（injonly）
python code/remote/train_acm.py --dataset_dir code/dataset_ssdd \
  --output_dir code/runs/abl_injonly_s13 --variant nano --resolution 512 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --seed 13 --acm --acm_inject_only

# 消融：去掉 PV 监督（nopv，pv_weight=0）
python code/remote/train_acm.py --dataset_dir code/dataset_ssdd \
  --output_dir code/runs/abl_nopv_s13 --variant nano --resolution 512 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --seed 13 --acm --acm_pv_weight 0.0

# lambda_art 敏感性：--acm_lam_art 0.5 或 2.0（默认 1.0）
```

`run_train.py` 是本地编排远程服务器的可选入口：它会读取 `server_config.json`（模板由 `remote_utils.py` 生成，**不要提交真实密码**），支持 `setup / start / status / log / stop / queue / download-m1 / eval` 等子命令；也可直接把 `train_acm.py` 放到服务器 Python 环境运行。

主实验/消融的 FPPI 与开火率由统一工具计算：

```bash
python code/tools/fppi_eval.py \
  --gt code/runs/ghost_evalset/ssdd_clean/_annotations.coco.json \
  --dt remote_artifacts/eval_acm/acm_main/coco_results_test.json \
  --img_dir code/runs/ghost_evalset/ssdd_clean \
  --out code/runs/fppi_acm/acm_s13_clean --conf 0.3

python code/tools/ghost_attribution.py \
  --gt code/runs/ghost_evalset/ssdd_inj/_annotations.coco.json \
  --dt remote_artifacts/eval_acm/acm_ssdd_inj/coco_results_test.json \
  --dt_clean remote_artifacts/eval_acm/acm_ssdd_clean/coco_results_test.json \
  --arts code/runs/ghost_evalset/ssdd_inj/artefacts.json \
  --out code/runs/eval_acm/attr_acm_s13.json
```

评测结果摘要与逐图 CSV 已保存在 `results/main/`，可与论文表 1a–1c、表 3 和图 7–10 核对。

### 6.3 11 模型外部基线复现

所有外部基线均从 COCO 预训练权重开始，SSDD 928/232/46 同划分，100 epochs、patience=25、seed=13、batch=8（RT-DETR-l 640/512 与 D-FINE-S 同协议配置见各自 `run_config.json`），统一离线评测。

**Ultralytics 系列（YOLO11n/YOLOv8s/YOLO11s/YOLO26s；RT-DETR-l）**

```bash
# 以 YOLO11n 为例；其他模型将权重/名称/超参按表替换
python code/sota/run_baseline.py \
  --weights yolo11n.pt --name yolo11n_s13 --data code/dataset_ssdd_yolo/data.yaml \
  --epochs 100 --patience 25 --imgsz 640 --batch 8 --workers 4 --seed 13 --cache true

python code/sota/eval_sota.py \
  --weights code/runs/sota/yolo11n_s13/weights/best.pt --name yolo11n_s13 --imgsz 640

# RT-DETR-l（640）；公平性对照使用 --imgsz 512、--name rtdetr_l_s13_512
python code/sota/run_baseline.py \
  --weights rtdetr-l.pt --name rtdetr_l_s13 --data code/dataset_ssdd_yolo/data.yaml \
  --epochs 100 --patience 25 --imgsz 640 --batch 8 --workers 4 --seed 13 --cache true
python code/sota/eval_sota.py --weights code/runs/sota/rtdetr_l_s13/weights/best.pt --name rtdetr_l_s13 --imgsz 640
```

**最新 YOLO（YOLOv12s / YOLOv13s）**：使用对应官方 ultralytics 兼容环境与 COCO 权重，完整启动/续训脚本见 `code/sota/run_yolo12s_task.ps1`、`run_yolov13s_task.ps1`、`resume_yolov13s.py`；训练完成后同样调用 `eval_sota.py --imgsz 640`。YOLOv13s 曾在环境修复后从 `last.pt` 续训至 100 epochs，日志与最终结果保留在 `results/sota/yolov13s_s13/`。

**D-FINE-S**

```bash
# 先按 4.2 配置官方 D-FINE 仓库、数据集与权重；训练入口为上游 train.py
# 训练完成后用本仓库统一离线评测器（在 D-FINE 仓库目录或设置 PYTHONPATH 指向其根目录）
python code/sota/eval_dfine_sota.py \
  --config code/sota/dfine_configs/dfine_hgnetv2_s_ssdd.yml \
  --checkpoint <path-to-best_stg1.pth> --name dfine_s_s13 --imgsz 640

# 汇总 11 模型 CSV / JSON / Markdown
python code/sota/compile_sota.py
```

`compile_sota.py` 会读取 `code/runs/sota/<run>/eval/summary.json` 等产物重建 `sota_comparison.csv`；仓库内 `results/sota/` 保存了已评测的摘要与逐图 CSV，因此即使不重新训练，也可直接核对数值和重绘对比图。

### 6.4 图表复现

```bash
python paper/figures/generate_final_figures.py          # 图 1–11 等主图
python paper/figures/generate_sota_real_sar_figures.py  # 图 18–22（11 模型 SOTA 可视化）
```

两个脚本最初在作者工作区使用绝对路径读取完整 `code/runs/sota/` 与 `kimipaper/figures/final_data/`；按本仓库布局使用时，请把脚本顶部的数据根路径改为仓库内的 `results/` 与 `paper/figures/final_data/`。图 18–22 对应的逐面板 CSV、输入文件清单与 SHA256 位于 `paper/figures/final_data/fig18_22_manifest.json`；其余图的数据与来源哈希见同目录 `manifest.json`。图 12–17 的案例数据与脚本在 `paper/figures/real_sar_figures/`。

---

## 7. 结果数据与指标解释

### 7.1 文件对应关系

| 论文位置 | 仓库数据 |
|---|---|
| 表 1d / 图 5(e)-(f) / 图 21 | `results/sota/sota_comparison.csv`、`paper/figures/final_data/fig05_protocol_baseline_map.csv`、`fig05_protocol_baseline_fppi_firing.csv`、`fig21_sota_regional_metrics.csv` |
| 表 1e / 图 21 | `paper/figures/final_data/fig21_sota_regional_metrics.csv` |
| 表 1f / 图 18–19 | `paper/figures/final_data/fig18_19_sota_representative_cases.csv` |
| 图 20 | `paper/figures/final_data/fig20_sota_heatmap_panels.csv` |
| 图 22 | `paper/figures/final_data/fig22_sota_spatial_fp_summary.csv` |
| 表 1a–1c 主结果 / 多种子 | `results/main/m1_summary/m1_summary.csv`、`results/main/eval_acm/`、`results/main/fppi_acm/` |
| 各外部基线 | `results/sota/<run>/eval/summary.json`、`run_config.json`、`args.yaml`、`results.csv`、`log`、`server_results_manifest.json` |

### 7.2 为什么 FPPI/开火率不直接转化为 mAP

- **mAP** 是在干净 test 上按置信度排序、跨 IoU 0.50–0.95 平均的目标发现/定位指标；
- **FPPI/开火率** 是在固定 `conf=0.3` 工作点下衡量伪影误报负载；
- SP-DETR 通过 ACM 与 PV 学习“哪些船形响应不应报告”，降低伪影区域得分，并未增加新的舰船特征；因此可能出现 **FPPI/开火率大幅下降而 mAP 基本持平或略降**，以及跨域召回保守化（HRSID 零样本 −4.1 pp）。这属于精确率/物理一致性/部署可靠性收益，不是通用精度收益。
- 相关数据：seed 13 相对宿主 mAP 0.6208→0.6368，SSDD 注入 FPPI 2.022→0.413，开火率 13.61%→2.37%；但三种子均值仅 0.618→0.619，论文已如实报告。

### 7.3 数据完整性

- 已归档的运行目录包含 `server_results_manifest.json`（服务器文件逐文件 SHA256；个别早期运行未生成该 manifest，但保留 `eval/summary.json` 与配置/日志）；图表数据包含 `fig18_22_manifest.json` 与 `manifest.json`（输入来源与输出 PNG/PDF 的 SHA256）。可在本地复核：

```bash
python - <<'PY'
import hashlib, json
from pathlib import Path
for mf in [
    Path("paper/figures/final_data/fig18_22_manifest.json"),
    Path("paper/figures/final_data/manifest.json"),
]:
    if not mf.exists():
        continue
    data = json.loads(mf.read_text(encoding="utf-8"))
    print(mf, "keys:", list(data)[:10])
PY
```

> 备注：仓库中的 `results/sota/sota_comparison.csv` 与论文表 1d 完全一致；任何图表重绘请以该 CSV 和 `eval/summary.json` 为准，不要手动改数。

---

## 8. 引用与声明

- 论文稿件：[paper/04-论文正文.md](paper/04-论文正文.md)（当前为中文工作稿，正式发表信息确定后更新引用）。
- 本仓库公开的是**实际实验产物对应的代码、配置、摘要与图表源数据**；不重新分发原始 SSDD/HRSID 影像与第三方模型权重，请遵守各数据集和上游模型许可。
- 对结果表述有争议时，以 `results/` 中的原始摘要与 SHA256 清单为准；欢迎在 GitHub Issues 中指出可复现性问题。
