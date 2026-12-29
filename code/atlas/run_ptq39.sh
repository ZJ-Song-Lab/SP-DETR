#!/bin/bash
# 启动 modelslim PTQ（miniconda py3.9 + CANN 运行时），nohup 后台跑
set -e
cd /root/atlas_exp
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh
nohup /usr/local/miniconda3/bin/python3.9 scripts/ptq_ms.py \
    < /dev/null > ptq_ms.log 2>&1 &
echo PTQ_LAUNCHED pid=$!
