# Atlas 200I DK A2 板端 mAP 掉点：原因总结与改进意见

日期：2026-10-31 ~ 11-01
范围：RF-DETR nano @ 512（SSDD 微调）部署到 Ascend 310B4 的精度差异定位
状态：**根因定位 + 修复验证完成**（Gather 化绕开后 mAP 0.4745 → 0.5697，见 §4.4/§5）

---

## 1. 现象

| 模型 | 环境 | test mAP50:95 | 检测数(conf 0.3) |
|---|---|---|---|
| nano@512 微调 | 本地 ONNX Runtime (CPU fp32) | **0.5966** | 175 |
| nano@512 微调 | 板上 OM（默认参数转换） | **0.4745** | 144 |
| nano@512 微调 | 板上 OM（**Gather 化 token 化修复版**） | **0.5697** | 168 |
| 差距（原始 OM） | | **-12.2 点** | -31 |
| 差距（修复版 OM） | | **-2.7 点** | -7 |

AP 分解（板上 FP16 OM vs 本地 ORT）：

| 指标 | 板上 | 本地 | 差 |
|---|---|---|---|
| AP | 0.4745 | 0.5966 | -12.2 |
| AP50 | 0.7680 | 0.8935 | -12.6 |
| AP75 | 0.5109 | 0.6860 | **-17.5** |
| AP small | 0.4069 | 0.4982 | -9.1 |
| AR max10 | 0.4907 | 0.6157 | -12.5 |

注意：`code/README.md` §5.1 记录的 "M0-3 官方模型 mAP 差 0.0003、FP16 转换无掉点" 结论**已被本轮实验推翻**——当时的 0.0003 差异在 0.03 的评估底噪下属于 1% 假对齐（详见 §3-G）。

## 2. 掉点机制（已量化）

用同一输入（`in.npz`，两端 md5 一致）逐位对比，并在 decode 层面对比 conf 0.3 检测集合：

**单图对比（同一张图，ref 检测分数 0.935）**

| 变体 | 分数漂移 | 框 IoU |
|---|---|---|
| 本地 PyTorch fp32 | +0.0000 | 1.0000 |
| 本地 PyTorch **fp16** | **+0.0000** | **0.9982** |
| 板上 OM fp32 模式 | -0.0137 | 0.9402 |
| 板上 OM fp16 模式 | -0.0135 | 0.9398 |

**全 test 分数分布**

| | 检测数 | 分数均值 | 边缘带(0.3-0.4) |
|---|---|---|---|
| 本地 ORT | 175 | 0.818 | 6 |
| 板上 OM | 144 | 0.754 | 9 |

结论——掉点是两个机制的叠加，均为**系统性**（方向一致、幅度稳定）而非随机：
1. **分数全谱系下移**（均值 -0.064，低分检测相对漂移更大）：conf 0.3 阈值边缘检测被截断（175→144），召回下降（AR -12.5）。conf 降到 0.1 只恢复 3.5 点，仍差 9.9——不是单纯截断效应。
2. **框回归精度退化**（单图 IoU 0.94）：AP75 降幅（-17.5）大于 AP50（-12.6），框质量的系统性退化。
3. 单图上高置信度检测（0.935）只漂移 -0.0135——**低置信度 query 是误差放大器**（其 logit 靠近决策边界，同样大小的 logit 漂移造成大得多的分数/排序变化）。

## 3. 根因排除矩阵

| # | 假说 | 实验 | 结果 |
|---|---|---|---|
| A | 前后处理/物料/环境 | 本地复用板上同款 preprocess/decode；输入 npz md5 对账 | **排除**（逐位一致） |
| B | GridSampler2D NPU 实现 | 官方 pixel_row_grid_sample 替换导出 gather 版 ONNX（GridSample=0，与原 ONNX diff<1.1e-05，本地 mAP 0.5966 对齐）；板上转 OM | **排除**（板上漂移 -0.0130/-0.0135 未变，gather 图单图甚至丢目标） |
| C | 精度模式（fp16 数据 dtype） | PRECISION_MODE=must_keep_origin_dtype 重转 | **排除**（漂移 -0.0137 与 FP16 模式相同） |
| D | fp16 计算固有精度 | 本地 PyTorch fp16 全 test 评估 | **排除**（mAP 0.5947，仅 -0.002；单图漂移 +0.0000） |
| E | 算子实现选择（approx kernel） | op_select_implmode=high_precision 重转（×fp16/fp32 两种精度模式） | **排除**（漂移 -0.0135/-0.0137，与默认完全一致） |
| F | gather 索引算术 fp16 溢出 | gather OM fp32 重转 | **排除**（同 C/E 交叉，未恢复） |
| G | 官方模型是否同样掉 | 官方 384 预训练模型 dump 对比 | 板上同样 ~1.0 级偏差；此前"M0-3 对齐 0.0003"为假对齐（0.03 底噪下的 1% 差异，弱证据） |
| H | ATC 图编译（fusion/常量折叠/算子下沉）对 backbone 段的处理 | **子图二分**（见 §4） | **← 定位到此** |

辅助证据：
- 板上所有 OM 变体（原图/gather × fp16/fp32 × hp/perf，共 6 种组合）的单图漂移全部落在 **-0.0135±0.0002 / IoU 0.94** 的极窄区间——**确定性、同源**的数值路径差异，与开关组合无关。
- ATC 转换日志存在 `Op [/transformer/Expand_2] does not hit the high-priority operator information library` 警告。
- 模型算子构成：129×MatMul + 46×LayerNormalization + 16×Softmax + 12×Erf(GELU) + 9×Conv——主体是 DINOv2 backbone（817 节点）+ LW-DETR transformer（603 节点）。

## 4. 子图二分判定（决定性实验）

把微调模型 ONNX 切成两段（`tools/split_graph.py`，onnx.utils.extract_model）：
- **段A**：DINOv2 backbone + projector（819 节点），输入 1×3×512×512 → 输出 1×256×32×32
- **段B**：transformer（encoder+decoder）+ 检测头（825 节点），输入 1×256×32×32 → 输出 dets/labels
- 段B 已验证与完整图输出等价（diff < 1.1e-05，即与 gather 替换同水平）

板上流程：段A 转 OM 喂原始输入 dump 特征；段B 转 OM 分别喂 [本地 ORT 参考特征] 和 [板上段A 输出]。

## 4. 根因判定（子图二分 → 逐层 → 算子级定位，全部实验链）

### 4.1 二分与逐层（定位到误差从哪进入）

| 实验 | 方法 | 结果 |
|---|---|---|
| 段A backbone（DINOv2+projector） | 转 OM dump 特征 vs 本地 ORT | **偏**：max\|diff\|=1.078、SNR 18.2dB |
| 段B transformer+head（喂干净 ORT 特征） | 转 OM dump vs 完整图 ORT | **也偏**：dets 1.03 / labels 8.57（干净输入下自己产生偏差） |
| backbone 12 层逐层 dump | 一次转换 13 输出，误差增长曲线 | **第 0 层输出就已偏**（max 1.04 / SNR 11.4dB），逐层放大 50 倍（max 54.6）——误差源头在 backbone 入口 |
| embeddings 输出（layer.0 的输入） | 同上追加 | **已偏**：max 1.44 / SNR 13.3dB |
| PatchEmbed Conv 输出 | 同图暴露 Conv 输出 | **干净**：max 5.9e-4 / SNR 63.7dB（fp16 正常水平） |

误差在 **Conv 输出（干净）与 embeddings 输出（脏）之间**产生——中间只有 Reshape/Transpose/Slice/Concat/Tile 等**纯数据搬运算子**和一次与常量的逐元素 Add，没有任何浮点计算。

### 4.2 污染模式（实锤：数据错排，不是算术误差）

对 Transpose 输出（1,1024,384）逐元素分析（`tools/emb_corrupt_pattern.py`、`emb_corrupt_deep.py`）：

- 污染元素 7900/393216 = **2.0%**，污染 token 224/1024
- **通道维：恰好全部 c ≡ 7 (mod 8) 的 48 个通道**——即每个 8 元素（128-bit）fp16 向量的最后一个 lane
- **token 维：8 段、每段 28 个连续位置**，起点 96+124k（k=0..7），在 32×32 空间网格上呈规律斜带
- cls token 路径（Where/Expand/Slice/Tile）**完全精确**（diff=0）
- **污染值 = 污染集合内部的原值置换**（500 个 board 污染值中 435 个与污染集合内某 ref 值精确相等）——数据被搬运到了错误位置，不是算错
- 同一 OM 中 Conv 输出干净、其 Reshape+Transpose 下游脏 → 污染发生在 **token 化数据搬运（Reshape→Transpose 或其融合内核）**

### 4.3 根因结论

**ATC 编译后的 OM 中，DINOv2 PatchEmbed 之后的 token 化路径（`Conv(1,384,32,32) → Reshape(1,384,1024) → Transpose(0,2,1) → (1,1024,384)`）的数据搬运内核发生结构性错排**：c≡7(mod 8) 通道 × 8 个 28-token 段共 ~2% 元素被错误路由。该污染：

- **与精度模式无关**（fp16/fp32 模式、high_precision/high_performance 全部同样偏差，见 §3-C/E）——因为它是错排不是舍入
- **确定性**（同一输入恒定复现，6 种 OM 变体漂移全部 -0.0135±0.0002）
- **被 12 层 transformer 逐层放大**（max 1.04 → 54.6，信噪比 11dB → 8dB），最终 backbone 特征 SNR 18.2dB、检测分数均值 -0.064、框 IoU 0.94、**mAP -12.2 点**
- 段B 自身另有 ~1.0 级偏差（transformer 算子如 LayerNorm/Softmax 的 NPU 实现亦非 bit-exact），但**首要误差源是 token 化错排**——它是从第 0 层就存在、且幅度最大的确定性偏差

### 4.4 修复验证（两个方案：重排失败 → Gather 化成功）

**方案 1（失败）：等价算子重排**。把 token 化改写为数学等价的 `Conv → Transpose(0,2,3,1) → Reshape(1,1024,384)`（先 NHWC 转置再展平，`tools/fix_tokenizer.py`）。本地 ORT 与原版逐位一致（dets/labels diff=0.000e+00），但板上转换后输出与原版**逐位相同**（dets/labels same=True，decode 层漂移 1.0536/8.3430 与原版完全一致）——**ATC 的 ONNX 优化器把等价改写规范化回了同一内核序列**。结论：绕开 ATC 数据搬运 bug 不能靠"数学等价的算子重排"，ATC 会做规范形合并。

**方案 2（成功）：Gather 化 token 化**（`tools/fix_tokenizer_gather.py`）。把数据搬运从 Transpose 内核换成显式索引收集：

```
原：Conv(1,384,32,32) → Reshape(1,384,1024) → Transpose(0,2,1) → (1,1024,384)
新：Conv(1,384,32,32) → Reshape(1,393216) → Gather(axis=1, 常量索引) → Reshape(1,1024,384)
    索引语义：输出展平位置 i = t*384+c ← 源位置 c*1024+t（int32 常量，1.6MB）
```

Gather 是显式数据收集内核（板上 gather-sampler 已证明其搬运正确），ATC 无法把它模式匹配回 Transpose。三级验证：

| 验证层 | 结果 |
|---|---|
| 本地 ORT 等价性 | dets/labels **逐位一致**（diff=0.000e+00） |
| 板上 trace 8 探针（embeddings 段） | out_0（原 Transpose 位）从 max 1.4426 / SNR 13.4dB → **max 5.9e-4 / SNR 63.7dB**（与 Conv 输出同水平，纯 fp16 舍入）；污染元素 **7900 → 0**；cls 路径仍精确（diff=0）；8 张量全部干净 |
| 板上全模型单图 | 分数漂移 -0.0135 → **-0.0040**，框 IoU 0.9399 → **0.9900** |
| 板上全 test（46 图，conf 0.3） | mAP 0.4745 → **0.5697**（+9.5 点），AP50 0.7680→0.8669，AP75 0.5109→0.6349，检测数 144→168 |

**一个关键弯路**：方案 2 首次实施在 gather 版 ONNX（GridSample→Gather 替换版）上，trace 验证 PASS 但全 test 46 图**全部 0 检测**——因为 gather 版自身在板上 transformer 段有更大的破坏（单图 labels diff 8.34 vs 原始版 2.99，单图即丢目标），token 化修好了也被段B 毁掉。改到**原始 GridSample 版 ONNX**（板上 0.4745 的源模型）上重做后得到上表结果。教训：**多 bug 叠加时，修复必须建立在"当前表现最好"的基线变体上**，否则会误判修复无效。

修复后残余 -2.7 点（0.5697 vs 0.5966）归因于段B（transformer+head）非 bit-exact 实现：喂干净 ORT 特征时段B 自身即产生 ~1.0 级 dump 偏差 / 单图漂移约 -0.004，与修复后实测残余完全同量级——token 化错排的贡献已被完全消除。

### 4.5 新 checkpoint 复验 + E7 FP16 基准（2026-11-03，s13）

修复方式应用到独立 checkpoint（nano_s13 导出 ONNX，`fix_tokenizer_gather.py --src/--out` 参数化，本地 ORT 逐位等价 diff=0），
同一板同一 test 集复验。两种 conf 口径（未修复板上结果是 conf0.1 跑的，补同口径对比）：

| 变体（s13，46 图） | conf | mAP | AP50 | AP75 | 检测数 | vs 本地 ORT 同口径 |
|---|---|---|---|---|---|---|
| 本地 ORT（gathertok ONNX） | 0.1 | 0.613 | — | — | 226 | — |
| 板上未修复 fp16 | 0.1 | 0.4837 | 0.8173 | 0.5116 | 3157 | **-12.9 点** |
| 板上未修复 fp32(must_keep) | 0.1 | 0.4827 | 0.8164 | 0.4972 | 3165 | -13.0 点（精度模式无关性在 s13 同样成立） |
| **板上修复 fp16** | **0.1** | **0.5846** | 0.9088 | 0.6485 | 220 | **-2.8 点** |
| 本地 ORT（gathertok ONNX） | 0.3 | 0.5998 | 0.9039 | 0.6902 | 181 | — |
| 板上修复 fp16 | 0.3 | 0.5660 | 0.8759 | 0.6294 | 175 | -3.4 点 |
| **板上修复 fp32(must_keep)** | 0.3 | 0.5619 | 0.8673 | 0.6185 | 174 | -3.8 点（与 fp16 修复版在评估底噪内一致） |
| GPU PyTorch eval（参照） | — | 0.6238 | — | — | — | eval_ssdd.py 口径 |

**结论：gathertok 修复在独立 checkpoint 上复验成功**——同口径（conf0.1）恢复 **+10.1 点**，
残余 **-2.8 点**与旧模型 -2.7 点一致，段B fp16 固有残余具可复现性。

**fp32 变体判定（残余归因收口）**：修复版 fp32(must_keep_origin_dtype) 全测 mAP **0.5619**，
与 fp16 修复版 0.5660 的差异在 SSDD 46 图评估底噪（~0.03）内——**段B 残余与精度模式无关**，
即残余不是 ATC fp16 舍入造成的（§3-C 的"fp32 漂移与 fp16 相同"结论在错排修复后依然成立，
现在残余只剩段B 的 ATC 编译层固有差异）。**压缩残余需走 §5.1-3 的段B 算子级定位路线，
而非精度开关**；部署建议维持 fp16——fp32 延迟代价 1.90 倍（exec mean 622.6 vs 327.1 ms）且无精度收益。

E7 基准（修复版 OM，真实输入 `data/000011.jpg`，warmup 50 + n=500，npu-smi 0.5s 采样；v4 为板空闲时段最干净一跑）：

| 指标 | FP16（部署档） | FP32(must_keep，对照） |
|---|---|---|
| exec p50 / mean / p99 (ms) | 327.1 / 327.1 / 332.7（std 0.8） | 622.9 / 622.6 / 626.5（std 1.6） |
| e2e mean（另含 H2D/D2H 拷贝，ms） | 328.2 | 623.7 |
| FPS(exec) / FPS(e2e) | 3.06 / 3.05 | 1.61 / 1.60 |
| 功耗 bench（W，连续 500 次） | **8.90**（n=27，8.9~8.9） | **9.00**（n=29，9.0~9.1） |
| 功耗 idle（W） | 7.66 | 7.68 |
| FPS/W | **0.343** | 0.178（fp16 的 52%） |

- fp16 三次计时一致性：首跑 356.7 ms（共享板忙时）/ v2 331.9 / v4 327.1（std 0.8）——共享板负载波动 ~9%，表 4 取 v4。
- **fp32 延迟代价 1.90 倍、功耗 +0.1 W、能效减半，且 mAP 无收益（§4.5 表）→ 部署维持 fp16**，与残余归因结论互相印证。
- 功耗读数分辨率 0.1 W；负载下 npu-smi 响应变慢（实际采样 ~5-6s/条，500 次 bench 期约采 ~27 条）；
  负载增量（bench-idle）仅 ~1.2 W，因逐次推理间隔 NPU 占空比不满且含底噪。

功耗采样三次失败两次根因（均已修，`atlas/acl_bench.py`）：① `npu-smi` 位于 `/usr/local/sbin`，
nohup 非登录 shell 的 PATH 不含该目录（`shutil.which` + 候选绝对路径回退）；② 解析正则
`Power\(W\)\s*([0-9.]+)` 假设单行输出，而实际 `npu-smi info` 为竖线分隔表格（表头 "Power(W)" 后
是 "Temp(C)" 非数字、数据行无字段名），正则永远匹配不到——改为按表格第 4 字段解析（与
`conf01_power.sh` 的 awk 同口径）；③ phase 标签缺失——`timed_bench` 内含 warmup+bench 两段但
main 只切了 warmup/post，500 次计时功耗全落 warmup 标签（bench 恒 n=0）——加 `on_bench_start`
回调切换标签。计时数据不受任何一条影响。


### 4.6 INT8-PTQ：AscendQuant 忽略 offset + bias_q 补偿适得其反（2026-11-04 定稿）

**现象**：modelslim PTQ 量化版（`rfdetr-nano-s13-gt-int8ms.onnx`）上板路线全灭——所有变体 46 图 **0 检测、mAP 0.0000**；而同一量化模型本地 ORT 模拟（标准 QDQ 版 int8v2）mAP **0.5578**（conf0.3）/ 0.5733（conf0.1），量化本身只掉 ~0.8 点。

**上板时间线（板上日志复原）**：
- 原始 int8ms.onnx（opset17）：ATC **解析失败**——`No parser is registered for op [ai.onnx::17::AscendQuant]`，从未生成 OM，从未板测；
- ln11 手术版（opset11 + 原始 bias_q）：ATC 成功，队列启动即中断（`results_int8ms_c03` 只有空 vis 目录，无 summary）——**原始 bias_q 从未得到板上 mAP**；
- fixed4/6/7（bias_q 加 `-offa·colsum(Wq)` 补偿版）：板上 46 图全 0 检测（labels logits max -3.89 → sigmoid <0.02）。
- 修正：早期“原始量化版板上也 0.0000”的记录实为 fixed 系列结果，原始 bias_q 版被跳过了完整测试。

**定位链（104 tap board dump → 全图定罪）**：
1. **板上 dump 全扫描**（`sweep_matmul.py`，96 条 MatMul/Gemm 链）：给定相同上游输入，板上 tap 与“9 种量化语义”逐链对照——**唯一全忠实语义是 V7：`q = clip(round(X·sa), -128, 127)`，AscendQuant 的 `offset` 属性被板上完全忽略**；
2. **整图 V7 模拟**（`full_graph_sim.py`：AscendQuant→Mul/Round/Clip、AscendDequant→Mul(S)、modelslim 全部导出 quirk 修复）：从图输入复刻，104 tap 对照 board——row 83（offa=-128 大崩链）corr 0.978/slope 1.007，**V7 整图复刻 board 行为**，板上无算术错误；
3. **92/102（GridSample proposal 链）平反**：图声明 opset11 却含 opset16 的 GridSample（且 mode/padding_mode 为空串）导致本地子图 InvalidGraph；opset16 修复后 corr 0.9999——之前的“崩”纯属上游污染，GridSample 无罪；
4. **污染传播路径**（RF-DETR 为 two-stage 结构）：row 83 = encoder 头（enc_out_bbox_embed）→ proposal/ref_points 崩 → decoder cross_attn 的 GridSample 坐标乱 → rows 91-93/101-103 全崩 → 0 检测。

**root cause 定稿（两条叠加）**：
- **板侧（华为侧）**：Ascend310B4 的 AscendQuant 忽略 `offset` 属性（V7 语义），与 ONNX AscendQuant 定义不符；
- **模型侧（我方 fixed4 错误假设）**：fixed4 的 bias_q 补偿 `bias_q = b/S − offa·colsum(Wq)` 按 V1 语义（`q=round(X·sa)+offa`）设计。板上 V7 下 `q` 少了 offa，输出偏移 `−offa·colsum(Wq)×S`，offa=-128 的链（rows 83/85/94）偏移量级 5e4~1.6e6 → 全图崩 → mAP 0。**modelslim 导出的原始 bias_q=b/S 恰好按 V7 语义正确**——补偿是画蛇添足。
- 推导：V7 下原始 bias_q 输出 = `round(X·sa)@Wq×S + b = X@W + b + 量化噪声`，数学正确；权重对称量化（Wq 各通道分布对称），colsum(Wq) 小，即便语义偏离也不致大偏移。

**修复 v3 与验证**：`make_v3.py` 从 fixed4（继承全部 opset11 手术与 quirk 修复，ATC 兼容性已验证）回滚 **25 条 bias_q** 至原始值（其余 S/sa/权重逐位一致）；本地 V7 整图模拟冒烟（000011）：sigmoid max **0.008→0.29**（fixed4 模拟同图 0 检测，复刻板上行为，双向印证模拟可信）。

| INT8-PTQ 变体（s13，46 图） | conf | 板上 mAP | 检测数 | 说明 |
|---|---|---|---|---|
| fixed4/6/7（V1 补偿版） | 0.1 | 0.0000 | 0/46 图 | 补偿在 V7 板上为净误差 |
| **v3（原始 bias_q 回滚版）** | 0.3 | **0.3195** | 135 | 修复闭环：0.0000 → 0.3195 |
| **v3** | 0.1 | **0.3789** | 294 | |

板上冒烟（000011）：sigmoid col0 max **0.636**（fixed4 板上 0.02）。**残余 -24.7 点**（vs 板上 fp16 0.5660）归因 modelslim PTQ 量化质量而非执行错误：本地朴素 V7 整图模拟（同一 sa/S/bias）全测 mAP 仅 **0.0849**，板上 0.3195 优于朴素模拟 3.8×（ATC fusion 重标定部分救回），逐链忠实性已由 104 tap 定罪。本地 QDQ 独立量化管线（int8v2）0.5578 说明掉点上限可压缩，改善路径为混合精度/INT8-QAT（表 4 INT8-QAT 档）。

**E7 INT8 基准**（真实输入 000011，warmup 50 + n=500）：v3 exec p50 **203.85 ms**（p99 205.91，std 0.41）/ 8.9 W / FPS/W **0.549**——vs FP16 327.1 ms/8.90 W/0.343 FPS/W，**INT8 延迟收益 1.60×、能效 1.60×**（FPS 4.91 vs 3.06）。表 4 INT8-PTQ 档取 v3 数字。

## 5. 改进意见

### 5.1 立即可用（已验证）

1. **部署修复版模型**：`rfdetr-nano-ssdd512-gathertok.onnx`（板上 `models/rfdetr-nano-ssdd512-gathertok.om`，mAP **0.5697**，距本地 ORT -2.7 点）。生产链路直接采用 Gather 化 token 化的导出方式；同类 DINOv2 骨架模型（RF-DETR 全系）上板前都应检查 PatchEmbed 的 `Reshape→Transpose(0,2,1)` 路径。
2. **向华为报障**：CANN ATC 在 Ascend 310B4 上对 `Reshape(1,384,1024)→Transpose(0,2,1)` 数据搬运的结构性错排（~2% 元素、c≡7 mod 8 通道错排、确定性复现），附上 `tools/emb_corrupt_deep.py` 的复现模式与 trace 验证数据，请求在新版本修复。修复验证可用 `atlas/queue_traceg.sh` 一条队列复现。
3. **残余 -2.7 点的进一步压缩**（若需追平本地 ORT）：对段B（transformer+head）做同样的子图 dump 定位（首查 LayerNorm/Softmax/Erf 的 NPU 实现与 fp16 累积），可用 `msprobe/ptdbg-ascend` 直接到算子粒度；预期收益上限 ~2 点。

### 5.2 方法论沉淀

4. **先定位再优化**：本轮多个"直觉性"修复尝试（fp32 模式、gather 替换、high_precision）全部无效且各耗时 15~40 分钟转换——310B4 上任何精度问题都应先用**同输入 dump 逐位对比**（`tools/single_img_precision_cmp.py` 模式）建立基线，再上 mAP 评估。本次真正有效的定位链是：二分切图 → 逐层 → Conv/搬运二分 → 元素级模式（错排实锤）→ 针对性绕开。
5. **decode 层面对比才有判别力**：板上任意两个模型变体的 dump 输出之间都有 ~1.0 级偏差（低分 query 噪声放大），必须用 **decode 层面**（conf 阈值后的检测集合 + 匹配检测的分数/框漂移）对比。
6. **绕开 ATC bug 的正确姿势**：数学等价的算子重排（方案 1）会被 ATC 规范化回同一内核、完全无效；必须换成**语义相同但计算机制不同**的算子（常量索引 Gather、GatherElements 等），并用 8 探针 trace 子图快速验证（单次 ~10 分钟）再上全模型。
7. **多 bug 叠加时修复基线的选取**：修复必须建立在当前表现最好的基线变体上（本次为原始 GridSample 版），否则次要 bug 的噪声会淹没修复效果（gather 版教训：修复后 46 图 0 检测）。
8. **板上脚本防呆**：nohup 队列脚本中的路径必须先 `ls` 核实（本次 `queue_tokfix.sh` 因标注路径写错整队列推理空跑）；板上无 RTC（时钟 2022-04-09），判断完成只能靠文件 mtime/进程轮询，不能靠时间戳。

### 5.3 后续路线

9. **量化路线前置条件**：INT8 PTQ 之前必须用修复版模型重新对齐基线（当前 -2.7 点残余为段B 固有），否则量化误差与本底误差混叠，无法归因。
10. **评估底噪意识**：SSDD test 仅 46 张图，mAP 评估底噪 ~0.03。任何 <0.001 的"对齐"结论都不可信（M0-3 的教训）；跨端对比建议用检测数、AP75、AR 等多指标交叉验证。
11. **文档修正**：`code/README.md` §5.1 的"FP16 转换无掉点"结论应修正为"官方 384 模型在板上同样存在 ~1.0 级 dump 偏差；微调模型实测掉 12 点，根因为 ATC token 化数据搬运错排，Gather 化绕开后恢复至 -2.7 点"。

## 6. 复现资产

| 资产 | 位置 |
|---|---|
| 本地对照评估 | `tools/ort_baseline_eval.py`、`runs/ort_nano512/`（0.5966） |
| fp16 敏感性实验 | `tools/fp16_sensitivity_eval.py`、`runs/fp32_eval/`（0.5966）、`runs/fp16_eval/`（0.5947） |
| gather 导出 | `tools/export_unfold_onnx.py`、`runs/export_unfold_nano/` |
| 单图精度对比 | `tools/single_img_precision_cmp.py`、`runs/dump_nano/`（in/ref/6 种 OM 输出） |
| decode 层对比 | `tools/dump_decode_cmp.py`、`tools/gathertok_cmp.py` |
| 子图切分与逐层定位 | `tools/split_graph.py`、`tools/layers_cmp.py`、`runs/split_nano/` |
| embeddings 逐算子定位 | `tools/split_emb_trace.py`、`tools/trace_cmp.py`、`tools/emb_corrupt_deep.py` |
| 修复方案 1（失败，留档） | `tools/fix_tokenizer.py`、`runs/split_nano/rfdetr-nano-tokfix.onnx` |
| **修复方案 2（成功）** | `tools/fix_tokenizer_gather.py`（产出 `runs/split_nano/rfdetr-nano-ssdd512-gathertok.onnx`） |
| 板上验证队列 | `atlas/queue_traceg.sh`（trace 快验）、`atlas/queue_gtorig.sh`（全模型 ATC+dump+全 test）、`atlas/dump_generic.py`（板上 `/root/atlas_exp/scripts/`） |
| 板上修复版结果 | `runs/acl_gtorig/coco_results.json` → `atlas/post_eval.py`（**0.5697**）；板上 `models/rfdetr-nano-ssdd512-gathertok.om`、`results_gtorig/` |
| 板上结果（修复前） | `runs/acl_nano512/`（0.4745）等 |
