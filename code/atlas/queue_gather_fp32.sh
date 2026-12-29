#!/bin/bash
# gather ONNX fp32 重转（决定性实验：gather 图索引算术必须 fp32）
# 板上后台运行: nohup bash scripts/queue_gather_fp32.sh > atc_gather_fp32.log 2>&1 &
cd /root/atlas_exp || exit 1

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

# 1) gather ONNX + must_keep_origin_dtype 转换
export H=512 W=512 PRECISION_MODE=must_keep_origin_dtype
bash scripts/atc_convert.sh models/rfdetr-nano-ssdd512-gather.onnx models/rfdetr-nano-ssdd512-gather-fp32
echo "[queue] gather fp32 重转完成"

# 2) 单图 dump 对比（同 dump_in.npz 输入）
python3 scripts/dump_one.py --om models/rfdetr-nano-ssdd512-gather-fp32.om \
    --npz dump_in.npz --out dump_gather_fp32_out.npz
echo "[queue] dump 完成: dump_gather_fp32_out.npz"
