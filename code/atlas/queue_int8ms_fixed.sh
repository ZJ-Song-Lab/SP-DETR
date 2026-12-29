#!/bin/bash
# queue_int8ms_fixed.sh — 修复版 INT8-PTQ OM 全链路：dump 冒烟 → 全测 mAP → E7 计时功耗
cd /root/atlas_exp
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
OM=/root/atlas_exp/rfdetr-nano-s13-gt-int8ms-fixed4.om

echo "[1/6] dump smoke ..."
python3 dump_out.py $OM data/000011.jpg || exit 1

echo "[2/6] detect smoke ..."
python3 scripts/acl_infer.py --om $OM --input data/000011.jpg --vis 0 || exit 1

echo "[3/6] full eval conf=0.3 ..."
python3 scripts/acl_infer.py --om $OM \
    --input data --ann data/_annotations.coco.json \
    --out results_int8f4_c03 --conf 0.3 || exit 1

echo "[4/6] full eval conf=0.1 ..."
python3 scripts/acl_infer.py --om $OM \
    --input data --ann data/_annotations.coco.json \
    --out results_int8f4_c01 --conf 0.1 || exit 1

echo "[5/6] E7 bench ..."
python3 scripts/acl_bench.py --om $OM --input data/000011.jpg \
    --out bench_int8f4 --warmup 50 --runs 500 || exit 1

echo "[6/6] ALL_DONE"
