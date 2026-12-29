#!/bin/bash
# Gather 化 token 化（2 号修复方案）trace 快速验证：ATC 转换 + dump 8 探针
cd /root/atlas_exp || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH=/root/atlas_exp/pylibs:$PYTHONPATH

echo "== ATC emb_trace_gather =="
atc --model=models/emb_trace_gather.onnx --framework=5 --output=models/emb_trace_gather \
    --soc_version=Ascend310B4 --input_shape="input:1,3,512,512" \
    --input_format=NCHW --precision_mode=allow_fp32_to_fp16 --log=error \
    > atc_traceg.log 2>&1
echo "atc rc=$? $(ls -la models/emb_trace_gather.om 2>/dev/null)"

echo "== dump 8 probes =="
python3 scripts/dump_generic.py --om models/emb_trace_gather.om \
    --npz dump_in.npz --key x --out dump_traceg_out.npz > log_traceg_dump.log 2>&1
echo "dump rc=$? $(ls -la dump_traceg_out.npz 2>/dev/null)"
echo "== queue_traceg done =="
