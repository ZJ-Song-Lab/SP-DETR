#!/bin/bash
# 微型 QOperator 模型 ATC 支持性测试
set -e
cd /root/atlas_exp
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:$PYTHONPATH
atc --model=tiny_qop.onnx --framework=5 --output=tiny_qop \
    --soc_version=Ascend310B4 --input_shape=x:1,64 --log=error > atc_tiny.log 2>&1
echo "ATC_RC=$?"
grep -E 'ERROR|No parser|success' atc_tiny.log | tail -5 || true
ls -la tiny_qop.om 2>/dev/null && echo TINY_OM_OK || echo TINY_OM_FAIL
