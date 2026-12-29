#!/bin/bash
# fixed（bias_q 修复后）opset-11 手术量化 ONNX -> OM
set -e
cd /root/atlas_exp
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:$PYTHONPATH
nohup atc --model=rfdetr-nano-s13-gt-int8ms-fixed-ln11.onnx --framework=5 \
    --output=rfdetr-nano-s13-gt-int8ms-fixed-ln11 --soc_version=Ascend310B4 \
    --input_shape=input:1,3,512,512 --input_format=NCHW --log=error \
    < /dev/null > atc_fixed.log 2>&1 &
echo ATC_LAUNCHED pid=$!
