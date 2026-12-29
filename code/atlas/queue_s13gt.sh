#!/bin/bash
# queue_s13gt.sh — 等待修复版 s13 ATC 完成 → 全 test 推理（复现 queue_gtorig.sh 流水线）
OM=/root/atlas_exp/rfdetr-nano-s13-gt-fp16.om
cd /root/atlas_exp
n=0
while pgrep -f "atc.*s13-gathertok" > /dev/null; do
  sleep 60; n=$((n+1))
  if [ $n -gt 90 ]; then echo "[queue] 等待超时"; exit 1; fi
done
if [ ! -f $OM ]; then echo "[queue] OM 未生成（ATC 失败？查 atc_s13gt_fp16.log）"; exit 1; fi
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
echo "[queue] OM 就绪: $(stat -c %s $OM)B"
python3 scripts/acl_infer.py --om $OM --input data --ann data/_annotations.coco.json --out results_s13gt --conf 0.3
echo "[queue] 全 test 完成: results_s13gt/ 检测 $(python3 -c "import json;print(len(json.load(open('results_s13gt/coco_results.json'))))")"
