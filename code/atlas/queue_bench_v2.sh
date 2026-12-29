#!/bin/bash
# queue_bench_v2.sh — 等 fp32 链完成 → 修复版 acl_bench（npu-smi 绝对路径）重跑 E7 基准补功耗
# 顺带测 fp32 OM 延迟（fp32 精度路线的延迟代价）
RES32=/root/atlas_exp/results_s13gt_fp32/coco_results.json
cd /root/atlas_exp
n=0
while [ ! -f $RES32 ]; do
  sleep 60; n=$((n+1))
  if [ $n -gt 180 ]; then echo "[bench2] 等待超时（180 分钟无 fp32 results）"; exit 1; fi
done
while pgrep -f "atc --model" > /dev/null; do sleep 30; done
while pgrep -f "acl_infer.py" > /dev/null; do sleep 30; done
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
echo "[bench2] fp32 链完成，重跑 E7 基准（fp16 含功耗）"
python3 scripts/acl_bench.py --om rfdetr-nano-s13-gt-fp16.om --input data/000011.jpg --out bench_s13gt_fp16_v2 --warmup 50 --runs 500
echo "[bench2] fp32 OM 延迟基准"
python3 scripts/acl_bench.py --om rfdetr-nano-s13-gt-fp32.om --input data/000011.jpg --out bench_s13gt_fp32 --warmup 50 --runs 500
echo "[bench2] 完成: bench_s13gt_fp16_v2/ + bench_s13gt_fp32/"
