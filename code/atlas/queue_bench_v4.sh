#!/bin/bash
# queue_bench_v4.sh — 等 fp32_v2 bench 退出 → 修复 phase 标签后重跑（fp16_v4 + fp32_v3，bench 阶段功耗独立标签）
cd /root/atlas_exp
n=0
while pgrep -f "scripts/acl_bench.py" > /dev/null; do
  sleep 20; n=$((n+1))
  if [ $n -gt 60 ]; then echo "[v4] 等待超时"; exit 1; fi
done
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
python3 scripts/acl_bench.py --om rfdetr-nano-s13-gt-fp16.om --input data/000011.jpg --out bench_s13gt_fp16_v4 --warmup 50 --runs 500
python3 scripts/acl_bench.py --om rfdetr-nano-s13-gt-fp32.om --input data/000011.jpg --out bench_s13gt_fp32_v3 --warmup 50 --runs 500
echo "[v4] 全部完成"
