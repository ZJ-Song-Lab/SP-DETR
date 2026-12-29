#!/bin/bash
# 汇总各实验的最佳 val/ema_mAP_50_95 与产物状态（只读，不改动任何训练）
WS=/root/autodl-tmp/rfdetr_ssdd

date
echo "=== base 当前进度 ==="
grep -oE 'Epoch [0-9]+:' "$WS/logs/base_s7.log" | tail -1
grep -oE 'Epoch [0-9]+: .*val/mAP_50_95=[0-9.]+' "$WS/logs/base_s7.log" |
    sed -E 's/.*(Epoch [0-9]+).*(val\/mAP_50_95=[0-9.]+).*/\1 \2/' | sort -u -V | tail -6

echo
echo "=== 各实验概况 ==="
for d in "$WS"/output_*; do
    [ -d "$d" ] || continue
    n=$(basename "$d")
    f="$d/metrics.csv"
    if [ -f "$f" ]; then
        c=$(head -1 "$f" | tr ',' '\n' | grep -n 'val/ema_mAP_50_95' | head -1 | cut -d: -f1)
        rows=$(tail -n +2 "$f" | grep -c .)
        best=$(cut -d, -f"$c" "$f" | tail -n +2 | grep -v '^$' | sort -g | tail -1)
        last=$(cut -d, -f"$c" "$f" | tail -n +2 | grep -v '^$' | tail -1)
        ck=none
        [ -f "$d/checkpoint_best_total.pth" ] && ck=yes
        printf '%-20s rows=%-5s best=%-8s last=%-8s ckpt_best=%s\n' "$n" "$rows" "$best" "$last" "$ck"
    else
        echo "$n : no metrics.csv"
    fi
done

echo
echo "=== base 产物 ==="
ls -lh "$WS/output_base_s7/" 2>/dev/null | grep -E 'pth|metrics|yaml' || echo none

echo
echo "=== GPU ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
