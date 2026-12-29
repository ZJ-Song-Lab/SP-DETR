#!/bin/bash
# queue_e7_s13gt.sh — 等 mAP 流水线（results_s13gt/coco_results.json）完成 → E7 FP16 档测速/功耗基准
OM=/root/atlas_exp/rfdetr-nano-s13-gt-fp16.om
RES=/root/atlas_exp/results_s13gt/coco_results.json
cd /root/atlas_exp
n=0
while [ ! -f $RES ]; do
  sleep 60; n=$((n+1))
  if [ $n -gt 120 ]; then echo "[e7] 等待超时（120 分钟无 results）"; exit 1; fi
done
# 推理进程兜底（正常情况下 results 生成时推理已退出）
while pgrep -f "acl_infer.py" > /dev/null; do sleep 30; done
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
echo "[e7] results 就绪，开始基准: $OM ($(stat -c %s $OM)B)"
python3 scripts/acl_bench.py --om $OM --input data/000011.jpg --out bench_s13gt_fp16 --warmup 50 --runs 500
echo "[e7] 完成: bench_s13gt_fp16/bench.json"
