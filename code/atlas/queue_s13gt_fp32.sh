#!/bin/bash
# queue_s13gt_fp32.sh — 等 E7 基准完成 → FP32(must_keep_origin_dtype) 变体 ATC + 全 test
# 目的: token 化错排已修复后，测段B(transformer) 在全 fp32 计算下的残余（早期 §3-C 的
# "fp32 模式同样偏"是在错排主导时测的全模型漂移，未单独反映段B fp32 残余）
BENCH=/root/atlas_exp/bench_s13gt_fp16/bench.json
OM32=/root/atlas_exp/rfdetr-nano-s13-gt-fp32.om
cd /root/atlas_exp
n=0
while [ ! -f $BENCH ]; do
  sleep 60; n=$((n+1))
  if [ $n -gt 180 ]; then echo "[fp32] 等待超时（180 分钟无 bench）"; exit 1; fi
done
# 不与任何 ATC 并行（板 CPU 有限）
while pgrep -f "atc --model" > /dev/null; do sleep 60; done
. /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
echo "[fp32] E7 完成，开始 FP32(must_keep_origin_dtype) 转换"
atc --model=rfdetr-nano-s13-gathertok.onnx --framework=5 --output=rfdetr-nano-s13-gt-fp32 \
    --soc_version=Ascend310B4 --input_shape=input:1,3,512,512 --input_format=NCHW \
    --precision_mode=must_keep_origin_dtype --log=error > atc_s13gt_fp32.log 2>&1
if [ ! -f $OM32 ]; then echo "[fp32] OM 未生成（查 atc_s13gt_fp32.log）"; exit 1; fi
echo "[fp32] OM 就绪: $(stat -c %s $OM32)B"
python3 scripts/acl_infer.py --om $OM32 --input data --ann data/_annotations.coco.json --out results_s13gt_fp32 --conf 0.3
echo "[fp32] 完成: results_s13gt_fp32/coco_results.json 检测 $(python3 -c "import json;print(len(json.load(open('results_s13gt_fp32/coco_results.json'))))")"
