#!/bin/bash
B=/usr/local/Ascend/ascend-toolkit/latest/tools/modelslim/onnx/post_training_quant
echo "=== optimize_graph 实现 ==="
grep -n 'def optimize_graph' -A 25 "$B/util.py"
echo "=== dag 目录 ==="
ls "$B/dag"
echo "=== dag 里的 op 处理（找 LN/GridSample/decompose）==="
grep -rln 'LayerNormalization\|GridSample' "$B" | head
echo "=== label_free quantize_tool 关键流程 ==="
grep -n 'def quantize_model\|AscendQuant\|convert_version\|optimize' "$B/label_free/quantize_tool.py" | head -15
