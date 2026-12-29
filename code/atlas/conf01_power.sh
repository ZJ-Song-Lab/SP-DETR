#!/bin/bash
# conf01_power.sh — 修复版 fp16 OM 的 conf0.1 全测（对比口径补齐）+ 并行 npu-smi 功耗采样
# 背景: 未修复版板上结果是 conf0.1 口径（3157 检测），修复版需同口径对比；
#       顺带采样推理负载功耗（此前 bench 因 PATH 缺 /usr/local/sbin 采样全空）
cd /root/atlas_exp
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
rm -f power_c01.txt
( for i in $(seq 1 200); do
    /usr/local/sbin/npu-smi info | awk -F'|' '/310B4/{split($4,a," "); print a[1], a[2]}' >> power_c01.txt
    sleep 0.5
  done ) &
SAMP=$!
sleep 3   # 前 3s 空闲参照段
python3 scripts/acl_infer.py --om rfdetr-nano-s13-gt-fp16.om --input data --ann data/_annotations.coco.json --out results_s13gt_c01 --conf 0.1
kill $SAMP 2>/dev/null
echo "[c01] 检测 $(python3 -c "import json;print(len(json.load(open('results_s13gt_c01/coco_results.json'))))")"
echo "[c01] 功耗样本 $(wc -l < power_c01.txt) 条（含前 3s 空闲）"
