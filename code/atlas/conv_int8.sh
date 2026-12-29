#!/bin/bash
# INT8 QDQ ONNX -> OM（在板上 bash 执行，变量展开在板端完成，避开 SSH/PS 转义问题）
set -e
cd /root/atlas_exp
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh
# 前置 numpy/PIL（系统 python3 无 numpy），保留 set_env 的 tbe 路径
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:$PYTHONPATH
echo "PYTHONPATH=$PYTHONPATH"
nohup atc --model=rfdetr-nano-s13-gt-int8.onnx --framework=5 \
    --output=rfdetr-nano-s13-gt-int8 --soc_version=Ascend310B4 \
    --input_shape=input:1,3,512,512 --input_format=NCHW --log=error \
    < /dev/null > atc_s13int8.log 2>&1 &
echo LAUNCHED
