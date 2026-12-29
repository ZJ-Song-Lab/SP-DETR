#!/bin/bash
# tokenizer 修复版全模型：ATC 转换 + 单图 dump + 全 test 推理
cd /root/atlas_exp || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

echo "[queue] tokfix ATC 开始"
atc --model=models/rfdetr-nano-tokfix.onnx --framework=5 \
    --output=models/rfdetr-nano-tokfix \
    --soc_version=Ascend310B4 \
    --input_shape="input:1,3,512,512" \
    --input_format=NCHW \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error || { echo "[queue] ATC 失败"; exit 1; }
echo "[queue] ATC 完成"

# 单图 dump（与之前所有对比同输入）
python3 scripts/dump_one.py --om models/rfdetr-nano-tokfix.om \
    --npz dump_in.npz --out dump_tokfix_out.npz || exit 1
echo "[queue] 单图 dump 完成"

# 全 test 推理
python3 scripts/acl_infer.py --om models/rfdetr-nano-tokfix.om \
    --input /root/data/ssdd_roboflow/test \
    --ann /root/data/ssdd_roboflow/test/_annotations.coco.json \
    --out results_tokfix --conf 0.3 || exit 1
echo "[queue] 全 test 推理完成"
echo "[queue] 全部完成"
