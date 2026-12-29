#!/bin/bash
# PatchEmbed Conv + embeddings 输出：ATC 转换 + dump
cd /root/atlas_exp || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

echo "[queue] conv_emb ATC 开始"
atc --model=models/conv_emb.onnx --framework=5 \
    --output=models/conv_emb \
    --soc_version=Ascend310B4 \
    --input_shape="input:1,3,512,512" \
    --input_format=NCHW \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error || { echo "[queue] ATC 失败"; exit 1; }
echo "[queue] ATC 完成"

python3 scripts/dump_generic.py --om models/conv_emb.om \
    --npz dump_in.npz --key x --out dump_conv_out.npz || exit 1
echo "[queue] conv dump 完成"
echo "[queue] 全部完成"
