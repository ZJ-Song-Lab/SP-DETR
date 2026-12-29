#!/bin/bash
# ONNX -> OM 转换（在 Atlas 200I DK 板上运行，需已安装 CANNToolkit 的 atc 工具）
#
# 用法:
#   bash atc_convert.sh model.onnx            # 输出 model.om（同目录）
#   bash atc_convert.sh model.onnx rfdetr     # 输出 rfdetr.om
#
# 环境变量（可选）:
#   SOC=Ascend310B4       强制指定 SoC（缺省由 npu-smi 自动探测）
#   H=672 W=672           ONNX 无 onnx 包时手动指定输入尺寸
#   BATCH=1               batch（RF-DETR 导出为静态 batch=1）
#   PRECISION_MODE=allow_fp32_to_fp16   精度模式（追求精度可用 must_keep_origin_dtype）
#   INPUT_NAME=input      ONNX 输入节点名（RF-DETR 导出固定为 "input"）
#
# 说明:
#   - RF-DETR 导出契约: 输入 1x3xHxW fp32 NCHW，输出 dets(1xQx4) + labels(1xQxC)
#   - 模型含多尺度可变形注意力(ms_deform_attn)；若 atc 报算子不支持，
#     请先 source CANN 环境变量并升级到最新 CANN 版本:
#       source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -euo pipefail

ONNX="${1:-}"
OUT="${2:-}"

if [ -z "$ONNX" ]; then
    ONNX="$(ls ./*.onnx 2>/dev/null | head -1 || true)"
    [ -z "$ONNX" ] && { echo "用法: bash atc_convert.sh <model.onnx> [输出名]"; exit 1; }
fi
[ -f "$ONNX" ] || { echo "ONNX 文件不存在: $ONNX"; exit 1; }
[ -z "$OUT" ] && OUT="$(basename "${ONNX%.*}")"

INPUT_NAME="${INPUT_NAME:-input}"
INPUT_FORMAT="${INPUT_FORMAT:-NCHW}"
BATCH="${BATCH:-1}"
PRECISION_MODE="${PRECISION_MODE:-allow_fp32_to_fp16}"
H="${H:-672}"
W="${W:-672}"

command -v atc >/dev/null 2>&1 || {
    echo "找不到 atc。先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
}

# 从 ONNX 读取真实输入名与尺寸（板上装了 onnx 包时优先）
if python3 -c "import onnx" >/dev/null 2>&1; then
    read -r INPUT_NAME H W < <(python3 - "$ONNX" <<'PYEOF'
import sys
import onnx
m = onnx.load(sys.argv[1])
i = m.graph.input[0]
dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
print(i.name, dims[2], dims[3])
PYEOF
)
    echo "[atc] 从 ONNX 读到输入: $INPUT_NAME ${BATCH}x3x${H}x${W}"
else
    echo "[atc] 未装 onnx 包，使用 INPUT_NAME/H/W 缺省值: ${INPUT_NAME} ${BATCH}x3x${H}x${W}"
fi

# SoC 自动探测（Atlas 200I DK A2 为 Ascend 310B1~B4）
SOC="${SOC:-}"
if [ -z "$SOC" ]; then
    if command -v npu-smi >/dev/null 2>&1; then
        CHIP="$(npu-smi info 2>/dev/null | grep -oE '310[BP][0-9]|910[AB][0-9]?' | head -1 || true)"
        [ -n "$CHIP" ] && SOC="Ascend${CHIP}"
    fi
fi
if [ -z "$SOC" ]; then
    echo "[atc] 未探测到 SoC（npu-smi 不可用？），缺省使用 Ascend310B4"
    SOC="Ascend310B4"
fi

INPUT_SHAPE="${INPUT_NAME}:${BATCH},3,${H},${W}"

echo "================ ATC 转换 ================"
echo "  ONNX         : $ONNX"
echo "  SoC          : $SOC"
echo "  输入         : $INPUT_SHAPE ($INPUT_FORMAT)"
echo "  精度模式     : $PRECISION_MODE"
echo "  输出         : ${OUT}.om"
echo "=========================================="

atc --model="$ONNX" \
    --framework=5 \
    --output="$OUT" \
    --soc_version="$SOC" \
    --input_shape="$INPUT_SHAPE" \
    --input_format="$INPUT_FORMAT" \
    --precision_mode="$PRECISION_MODE" \
    --log=error

ls -lh "${OUT}.om"
echo ""
echo "完成: ${OUT}.om"
echo "下一步: python3 acl_infer.py --om ${OUT}.om --input <图片或test目录> --ann <_annotations.coco.json>"
