#!/bin/bash
# 子图二分定位: 段A(backbone, DINOv2+projector) 与 段B(transformer+head) 分别转 OM 并 dump。
# 判定: 段B 喂 ORT 参考特征 -> 若输出与 ORT 一致则误差在段A; 否则在段B。
# 连环 dump: 段B 喂板上段A 输出，提供板上端到端对照。
#
# 板上运行: cd /root/atlas_exp && nohup bash scripts/queue_split.sh > atc_split.log 2>&1 &
cd /root/atlas_exp || exit 1

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

FEAT_KEY="/backbone/backbone.0/projector/stages.0/stages.0.1/Transpose_1_output_0"

# 1) 段A: backbone（DINOv2 + projector）
atc --model=models/part_backbone.onnx --framework=5 \
    --output=models/part_backbone \
    --soc_version=Ascend310B4 \
    --input_shape="input:1,3,512,512" \
    --input_format=NCHW \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error
echo "[queue] 段A 转换完成"

python3 scripts/dump_generic.py --om models/part_backbone.om \
    --npz dump_in.npz --key x --out dump_part_a_feat.npz
echo "[queue] 段A dump 完成"

# 2) 段B: transformer + head（喂本地 ORT 参考特征）
atc --model=models/part_transformer_fixed.onnx --framework=5 \
    --output=models/part_transformer \
    --soc_version=Ascend310B4 \
    --input_shape="${FEAT_KEY}:1,256,32,32" \
    --input_format=NCHW \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error
echo "[queue] 段B 转换完成"

python3 scripts/dump_generic.py --om models/part_transformer.om \
    --npz feats_ref.npz --key "$FEAT_KEY" --out dump_part_b_out.npz
echo "[queue] 段B dump 完成"

# 3) 连环: 段B 喂板上段A 输出
python3 scripts/dump_generic.py --om models/part_transformer.om \
    --npz dump_part_a_feat.npz --key out_0 --out dump_part_b_chain.npz
echo "[queue] 连环 dump 完成"
echo "[queue] 全部完成"
