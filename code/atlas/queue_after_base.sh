#!/bin/bash
# 队列: 等 base@672 FP16 OM 完成 -> base 推理 -> nano@512 must_keep_origin_dtype 重转
# 板上后台运行: nohup bash scripts/queue_after_base.sh > queue_after_base.log 2>&1 &
# 注意: 禁用 set -u（set_env.sh 引用未定义的 LD_LIBRARY_PATH 会 unbound variable）
cd /root/atlas_exp || exit 1

while [ ! -f models/rfdetr-base-ssdd672.om ]; do sleep 60; done
sleep 20
echo "[queue] base OM 已就绪，开始 base FP16 推理"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

# 1) base@672 FP16 推理（conf 0.3，对照本地 ORT 基线 0.6318）
python3 scripts/acl_infer.py --om models/rfdetr-base-ssdd672.om \
    --input data --ann data/_annotations.coco.json \
    --out results_base672 --conf 0.3
echo "[queue] base 推理完成: results_base672/coco_results.json"

# 2) nano@512 must_keep_origin_dtype（fp32）重转，验证 FP16 掉点根因
export H=512 W=512 PRECISION_MODE=must_keep_origin_dtype
bash scripts/atc_convert.sh models/rfdetr-nano-ssdd512.onnx models/rfdetr-nano-ssdd512-fp32
echo "[queue] 全部完成"
