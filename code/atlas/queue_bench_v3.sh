#!/bin/bash
# queue_bench_v3.sh — 修复功耗解析后重跑 E7 基准（fp16 + fp32，各 warmup 50 + 500 次）
cd /root/atlas_exp
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
python3 scripts/acl_bench.py --om rfdetr-nano-s13-gt-fp16.om --input data/000011.jpg --out bench_s13gt_fp16_v3 --warmup 50 --runs 500
python3 scripts/acl_bench.py --om rfdetr-nano-s13-gt-fp32.om --input data/000011.jpg --out bench_s13gt_fp32_v2 --warmup 50 --runs 500
echo "[v3] 全部完成"
