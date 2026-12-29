#!/bin/bash
# Gather 化 token 化（2 号修复，建立在原始 GridSample 版上）全模型验证：
# ATC + 单图 dump + 全 test 推理
cd /root/atlas_exp || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

echo "== ATC rfdetr-nano-ssdd512-gathertok =="
atc --model=models/rfdetr-nano-ssdd512-gathertok.onnx --framework=5 --output=models/rfdetr-nano-ssdd512-gathertok \
    --soc_version=Ascend310B4 --input_shape="input:1,3,512,512" \
    --input_format=NCHW --precision_mode=allow_fp32_to_fp16 --log=error \
    > atc_gtorig.log 2>&1
echo "atc rc=$? $(ls -la models/rfdetr-nano-ssdd512-gathertok.om 2>/dev/null)"

echo "== dump 单图 =="
python3 scripts/dump_one.py --om models/rfdetr-nano-ssdd512-gathertok.om \
    --npz dump_in.npz --out dump_gtorig_out.npz > log_gtorig_dump.log 2>&1
echo "dump rc=$? $(ls -la dump_gtorig_out.npz 2>/dev/null)"

echo "== 全 test 推理 =="
python3 scripts/acl_infer.py --om models/rfdetr-nano-ssdd512-gathertok.om \
    --input /root/atlas_exp/data \
    --ann /root/atlas_exp/data/_annotations.coco.json \
    --out results_gtorig --conf 0.3 > log_gtorig_infer.log 2>&1
echo "infer rc=$? $(ls results_gtorig/ 2>/dev/null | head -3)"
echo "== queue_gtorig done =="
