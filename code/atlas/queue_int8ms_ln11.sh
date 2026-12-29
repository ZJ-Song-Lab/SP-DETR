#!/bin/bash
# queue_int8ms_ln11.sh — INT8-PTQ OM 全链路：冒烟 → 全测 mAP(conf 0.3/0.1) → E7 计时功耗
cd /root/atlas_exp
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
OM=/root/atlas_exp/rfdetr-nano-s13-gt-int8ms-ln11.om

echo "[1/5] smoke ..."
python3 scripts/acl_infer.py --om $OM --input data/000011.jpg --vis 0 || exit 1

echo "[2/5] full eval conf=0.3 ..."
python3 scripts/acl_infer.py --om $OM \
    --input /root/data/ssdd_roboflow/test \
    --ann /root/data/ssdd_roboflow/test/_annotations.coco.json \
    --out results_int8ms_c03 --conf 0.3 || exit 1

echo "[3/5] full eval conf=0.1 ..."
python3 scripts/acl_infer.py --om $OM \
    --input /root/data/ssdd_roboflow/test \
    --ann /root/data/ssdd_roboflow/test/_annotations.coco.json \
    --out results_int8ms_c01 --conf 0.1 || exit 1

echo "[4/5] E7 bench ..."
python3 scripts/acl_bench.py --om $OM --input data/000011.jpg \
    --out bench_int8ms_ln11 --warmup 50 --runs 500 || exit 1

echo "[5/5] ALL_DONE"
