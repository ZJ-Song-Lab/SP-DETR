#!/bin/bash
# embeddings+layer.0 子图：ATC 转换 + dump
cd /root/atlas_exp || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

echo "[queue] emb_layer0 ATC 开始"
atc --model=models/emb_layer0.onnx --framework=5 \
    --output=models/emb_layer0 \
    --soc_version=Ascend310B4 \
    --input_shape="input:1,3,512,512" \
    --input_format=NCHW \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error || { echo "[queue] ATC 失败"; exit 1; }
echo "[queue] ATC 完成"

python3 scripts/dump_generic.py --om models/emb_layer0.om \
    --npz dump_in.npz --key x --out dump_emb_out.npz || exit 1
echo "[queue] emb dump 完成"
echo "[queue] 全部完成"
