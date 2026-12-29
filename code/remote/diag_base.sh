#!/bin/bash
# 诊断 base 训练为何停止
WS=/root/autodl-tmp/rfdetr_ssdd
LOG="$WS/logs/base_s7.log"

date
echo "=== 进程 ==="
pgrep -af 'train_ssdd.py' | grep -v pgrep || echo "(无训练进程)"
pgrep -af 'queue_base.sh' | grep -v pgrep || echo "(无守护进程)"

echo
echo "=== queue_base2 尾部 ==="
tail -12 "$WS/logs/queue_base2.log"

echo
echo "=== base log 尾部（去掉进度条） ==="
tail -c 4000 "$LOG" | tr '\r' '\n' | grep -vE '^\s*$' | tail -30

echo
echo "=== 关键事件 ==="
grep -nE 'Early stopping|early_stop|Training completed|训练正常结束|次退出|OOM|Traceback|KeyboardInterrupt' "$LOG" | tail -15

echo
echo "=== metrics.csv ==="
cat "$WS/output_base_s7/metrics.csv"

echo
echo "=== epoch 计数 ==="
grep -oE 'Epoch [0-9]+:' "$LOG" | sort -u -V | tail -3
echo "出现过的最大 epoch:"
grep -oE 'Epoch [0-9]+:' "$LOG" | grep -oE '[0-9]+' | sort -n | tail -1
