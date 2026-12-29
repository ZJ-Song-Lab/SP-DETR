#!/bin/bash
# base 训练后的收尾：独立 eval（val+test 出 eval_results.json）→ 导出 ONNX
set -u
WS=/root/autodl-tmp/rfdetr_ssdd
PY=/root/miniconda3/bin/python
OUT="$WS/output_base_s7"
DATA=/root/autodl-tmp/data/ssdd_roboflow

cd "$WS" || exit 1

echo "########## 1/2 EVAL ########## $(date '+%F %T')"
PYTHONUNBUFFERED=1 "$PY" remote/eval_ssdd.py \
    --dataset_dir "$DATA" --output_dir "$OUT" \
    --variant base --resolution 672
echo "[eval] rc=$?"

echo
echo "########## 2/2 EXPORT ONNX ########## $(date '+%F %T')"
PYTHONUNBUFFERED=1 "$PY" remote/export_onnx.py \
    --output_dir "$OUT" --variant base --resolution 672
echo "[export] rc=$?"

echo
echo "########## 产物 ########## $(date '+%F %T')"
ls -lh "$OUT" | grep -E 'pth|json|onnx|csv'
ls -lh "$OUT/onnx" 2>/dev/null || echo "(无 onnx 目录)"
echo DONE
