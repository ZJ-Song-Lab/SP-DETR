#!/bin/bash
# SSDD 微调模型 ATC 转换脚本（板上运行）
# 用法: nohup bash run_atc_ssdd.sh <model.onnx> <out_name> <H> <W> > atc_xxx.log 2>&1 &
# 注意: 禁用 set -u —— set_env.sh 第1行引用未定义的 $LD_LIBRARY_PATH，
#       set -u 下会报 unbound variable 直接退出（且报错易被 >/dev/null 吞掉，表现为无声死亡）
M="${1:?用法: run_atc_ssdd.sh <model.onnx> <out_name> <H> <W>}"
OUT="${2:?缺输出名}"
H="${3:-512}"
W="${4:-512}"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="/root/atlas_exp/pylibs:${PYTHONPATH:-}"
export H="$H" W="$W"

cd /root/atlas_exp
bash scripts/atc_convert.sh "models/$M" "models/$OUT"
