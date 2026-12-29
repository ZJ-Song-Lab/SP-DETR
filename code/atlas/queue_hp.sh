#!/bin/bash
# 决定性实验: op_select_implmode=high_precision（算子实现选择，独立于 precision_mode）
#
# 证据链:
#   本地 PyTorch fp16 同图漂移 +0.0000 / IoU 0.998 （标准 fp16 代价≈0）
#   板上 OM fp32 模式     漂移 -0.0137 / IoU 0.9402
#   板上 OM fp16 模式     漂移 -0.0135 / IoU 0.9398 （两种精度模式漂移相同）
#   -> 误差不来自数据 dtype，而来自算子实现: 默认 op_select_implmode=high_performance
#      使用快速近似 kernel（exp/GELU/Softmax/LayerNorm 等 vector 算子）
#
# 板上运行: nohup bash scripts/queue_hp.sh > atc_hp.log 2>&1 &
cd /root/atlas_exp || exit 1

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

# 1) 原 ONNX + FP16 精度模式 + high_precision 算子实现
atc --model=models/rfdetr-nano-ssdd512.onnx --framework=5 \
    --output=models/rfdetr-nano-ssdd512-hp \
    --soc_version=Ascend310B4 \
    --input_shape="input:1,3,512,512" \
    --input_format=NCHW \
    --precision_mode=allow_fp32_to_fp16 \
    --op_select_implmode=high_precision \
    --log=error
echo "[queue] hp+fp16 转换完成"

# 2) 单图 dump 对比（同 dump_in.npz 输入）
python3 scripts/dump_one.py --om models/rfdetr-nano-ssdd512-hp.om \
    --npz dump_in.npz --out dump_hp_out.npz
echo "[queue] dump 完成: dump_hp_out.npz"

# 3) 原 ONNX + fp32 精度模式 + high_precision 算子实现（交叉验证）
atc --model=models/rfdetr-nano-ssdd512.onnx --framework=5 \
    --output=models/rfdetr-nano-ssdd512-hp-fp32 \
    --soc_version=Ascend310B4 \
    --input_shape="input:1,3,512,512" \
    --input_format=NCHW \
    --precision_mode=must_keep_origin_dtype \
    --op_select_implmode=high_precision \
    --log=error
echo "[queue] hp+fp32 转换完成"

python3 scripts/dump_one.py --om models/rfdetr-nano-ssdd512-hp-fp32.om \
    --npz dump_in.npz --out dump_hp_fp32_out.npz
echo "[queue] dump 完成: dump_hp_fp32_out.npz"
echo "[queue] 全部完成"
