#!/bin/bash
# E4 板上流水线（第二步）：等 SFRA OM 生成 → acl_infer 冒烟 → msprof 算子剖析
# 前置：atc_sfra_queue.sh（第一步）负责 ONNX→ATC→OM（等共享板其他 ATC 退出后自动启动）。
# 本脚本轮询 OM 文件出现后自动执行后续两步，全程 nohup 后台运行，日志见重定向文件。
set -u
cd /root/atlas_exp
# 注意：set -u 必须在 source 之后置位（华为 set_env.sh 会引用未定义变量，
# 在 set -u 下会静默退出脚本 —— 之前 pipeline 起不来即此原因）
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
set -u
# 私有 pylibs_np1（numpy 1.26.4）优先——共享 pylibs 的 numpy 被他方升级为 2.x 会拖累依赖链
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}

OM=models/rfdetr-nano-sfra.om

# 1) 等 OM 生成（上限 120 分钟，240 次 × 30s；queue 可能需等共享板 ATC 空闲）
echo "[wait] $(date '+%F %T') 等待 $OM 生成..."
found=0
for i in $(seq 1 240); do
    if [ -f "$OM" ]; then found=1; break; fi
    sleep 30
done
if [ "$found" != "1" ]; then
    echo "[fail] $(date '+%F %T') 120 分钟内 OM 未生成（ATC 可能失败，查 atc_sfra.log）"
    exit 1
fi
sleep 10   # 容忍 ATC 收尾写盘
echo "[om] $(date '+%F %T') OM 已生成:"; ls -lh "$OM"
npu-smi info | tail -4

# 2) 冒烟：单图推理（NPU 内存被常驻 track_server 共享，加载慢属正常）
echo "[smoke] $(date '+%F %T') 单图冒烟推理..."
python3 scripts/acl_infer.py --om "$OM" --input data/000011.jpg --vis 0 \
    --out results_sfra 2>&1 | tail -8
echo "[smoke] exit=$? $(date '+%F %T')"

# 3) msprof 算子剖析（与基线同条件：单图、同输入、同精度模式）
echo "[prof] $(date '+%F %T') msprof 剖析（与 M0-3 基线同条件）..."
rm -rf prof_sfra_raw
msprof --application="python3 scripts/acl_infer.py --om $OM --input data/000011.jpg --vis 0 --out results_sfra" \
    --output=/root/atlas_exp/prof_sfra_raw >/dev/null 2>&1
echo "[prof] msprof exit=$?"
CSV=$(find /root/atlas_exp/prof_sfra_raw -name 'op_statistic.csv' | head -1)
echo "[prof] op_statistic.csv: $CSV"
if [ -n "$CSV" ]; then
    echo "--- op_statistic 前 25 行 ---"
    head -25 "$CSV"
    AICPU=$(find /root/atlas_exp/prof_sfra_raw -name 'aicpu.csv' | head -1)
    echo "[prof] aicpu.csv: $AICPU"
    if [ -n "$AICPU" ]; then
        echo "--- aicpu.csv 全部 ---"
        cat "$AICPU"
    fi
else
    echo "[prof] 未找到 op_statistic.csv，msprof 输出目录："
    ls -R /root/atlas_exp/prof_sfra_raw | head -30
fi
echo "[done] $(date '+%F %T')"
