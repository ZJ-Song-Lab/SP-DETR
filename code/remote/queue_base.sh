#!/bin/bash
# base 训练守护脚本：显存不足时等待，OOM 后自动重试。
#
# 背景：这台 12GB 3080Ti 上还有别的会话在跑 nano 实验（output_nano_s13 等），
# 直接启动 base 会因显存被占而 OOM。这里先等到 GPU 空闲，再启动；
# 若训练中途因别的进程抢占而 OOM，则等显存释放后续训（会自动读 last.ckpt）。
set -u

WS=/root/autodl-tmp/rfdetr_ssdd
PY=/root/miniconda3/bin/python
LOG="$WS/logs/base_s7.log"
NEED_FREE_MB=9500      # base@672 batch4 多尺度峰值约 7GB，留 2.5GB 余量
MAX_TRY=8

free_mb() {
    nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits |
        awk -F', ' '{print $1 - $2; exit}'
}

wait_gpu() {
    while :; do
        local other
        other=$(pgrep -af 'train_ssdd\.py' | grep -v pgrep | wc -l)
        local f
        f=$(free_mb)
        if [ "$other" -eq 0 ] && [ "$f" -ge "$NEED_FREE_MB" ]; then
            echo "[queue] GPU 空闲 free=${f}MB $(date '+%F %T')"
            return 0
        fi
        echo "[queue] 等待: 其他训练进程=$other 空闲显存=${f}MB $(date '+%F %T')"
        sleep 20
    done
}

for try in $(seq 1 "$MAX_TRY"); do
    wait_gpu
    echo "[queue] 第 $try 次启动 base 训练 $(date '+%F %T')" | tee -a "$LOG"
    cd "$WS" || exit 1
    # 12GB 卡：expanded_scales 会把边长放大到 952，batch 8 实测 OOM(11.58GB)，
    # 改 batch 4 x accum 4 = 有效批 16（与官方微调配方一致，lr 无需调整）。
    PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$PY" remote/train_ssdd.py \
        --dataset_dir /root/autodl-tmp/data/ssdd_roboflow \
        --output_dir "$WS/output_base_s7" \
        --variant base --resolution 672 --epochs 80 \
        --batch_size 4 --grad_accum_steps 4 --num_workers 12 \
        --lr 1e-4 --lr_encoder 1e-4 --seed 7 --early_stopping_patience 20 \
        >> "$LOG" 2>&1
    rc=$?
    echo "[queue] 第 $try 次退出 rc=$rc $(date '+%F %T')" | tee -a "$LOG"
    if [ "$rc" -eq 0 ]; then
        echo "[queue] 训练正常结束" | tee -a "$LOG"
        exit 0
    fi
    if ! tail -n 40 "$LOG" | grep -q 'OutOfMemoryError'; then
        echo "[queue] 非 OOM 失败，停止重试" | tee -a "$LOG"
        exit "$rc"
    fi
    echo "[queue] 检测到 OOM，等待显存后重试 $(date '+%F %T')" | tee -a "$LOG"
    sleep 30
done
echo "[queue] 重试 $MAX_TRY 次仍失败，放弃" | tee -a "$LOG"
exit 1
