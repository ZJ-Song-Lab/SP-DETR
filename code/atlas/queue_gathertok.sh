#!/bin/bash
# Gather 化 token 化（2 号修复方案）全模型验证：ATC + 单图 dump + 全 test 推理
cd /root/atlas_exp || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

echo "== ATC rfdetr-nano-gathertok =="
atc --model=models/rfdetr-nano-gathertok.onnx --framework=5 --output=models/rfdetr-nano-gathertok \
    --soc_version=Ascend310B4 --input_shape="input:1,3,512,512" \
    --input_format=NCHW --precision_mode=allow_fp32_to_fp16 --log=error \
    > atc_gathertok.log 2>&1
echo "atc rc=$? $(ls -la models/rfdetr-nano-gathertok.om 2>/dev/null)"

echo "== dump 单图 =="
python3 scripts/dump_one.py --om models/rfdetr-nano-gathertok.om \
    --npz dump_in.npz --out dump_gathertok_out.npz > log_gathertok_dump.log 2>&1
echo "dump rc=$? $(ls -la dump_gathertok_out.npz 2>/dev/null)"

echo "== 全 test 推理（正确数据路径）=="
python3 scripts/acl_infer.py --om models/rfdetr-nano-gathertok.om \
    --input /root/atlas_exp/data \
    --ann /root/atlas_exp/data/_annotations.coco.json \
    --out results_gathertok --conf 0.3 > log_gathertok_infer.log 2>&1
echo "infer rc=$? $(ls results_gathertok/ 2>/dev/null | head -3)"
echo "== queue_gathertok done =="
