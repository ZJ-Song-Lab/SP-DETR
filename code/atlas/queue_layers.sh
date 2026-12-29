#!/bin/bash
# backbone 逐层 dump: 一次转换拿到 12 层 + 最终输出的板上输出，与本地 ORT 参考逐层对比，
# 画出误差增长曲线定位误差突增层。
#
# 板上运行: cd /root/atlas_exp && nohup bash scripts/queue_layers.sh > atc_layers.log 2>&1 &
cd /root/atlas_exp || exit 1

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

atc --model=models/layers.onnx --framework=5 \
    --output=models/layers \
    --soc_version=Ascend310B4 \
    --input_shape="input:1,3,512,512" \
    --input_format=NCHW \
    --precision_mode=allow_fp32_to_fp16 \
    --log=error
echo "[queue] 逐层转换完成"

python3 scripts/dump_generic.py --om models/layers.om \
    --npz dump_in.npz --key x --out dump_layers_out.npz
echo "[queue] 逐层 dump 完成"
echo "[queue] 全部完成"
