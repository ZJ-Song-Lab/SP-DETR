#!/bin/bash
# 小模型 ATC 冒烟：验证私有 pylibs_np1（numpy 1.26.4）下 GELib/TBE 初始化正常。
# 前置：tiny_atc_test.onnx 已上传到 /root/atlas_exp/（本机生成，ir_version=8/opset13）。
# 注意：本脚本必须在板上以 bash 文件运行（ssh 内联命令会因 PowerShell 展开 ${PYTHONPATH:-} 丢失 toolkit 路径）。
set -u
cd /root/atlas_exp
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1
set -u
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-} python3 -c 'import numpy; print("atc-side numpy:", numpy.__version__)'
atc --model=tiny_atc_test.onnx --framework=5 --output=tiny_atc_test_om \
    --soc_version=Ascend310B4 --input_shape=x:1,3,8,8 --log=error
rc=$?
echo "[tiny-atc] exit=$rc"
ls -lh tiny_atc_test_om.om 2>/dev/null
echo "[done] rc=$rc"
