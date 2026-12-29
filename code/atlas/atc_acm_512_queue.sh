#!/bin/bash
# ACM SSDD-512 ONNX -> OM 排队转换（板上 nohup 运行，复用 atc_m1_512_queue.sh 逻辑）
# 模型：ACM s13 best 权重导出的 512x512 静态 ONNX（标准 rfdetr-nano 部署图）
# 放行条件：无活跃他人 ATC（atc.bin 且 CPU%>2）且可用内存 >= 2200MB。
# 日志：/root/atlas_exp/atc_acm_512.log
set -u

MODELS=/root/atlas_exp
MAX_TRIES=3
MEM_MIN_MB=2200

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}
export TE_PARALLEL_COMPILER=2

wait_idle() {
    local n=0
    while true; do
        ACTIVE="$(ps -eo pcpu,comm | awk '$2=="atc.bin" && $1>2.0' | head -1)"
        AVAIL="$(free -m | awk '/^Mem:/{print $7}')"
        if [ -z "$ACTIVE" ] && [ "${AVAIL:-0}" -ge "$MEM_MIN_MB" ]; then
            return 0
        fi
        n=$((n + 1))
        if [ $((n % 20)) -eq 1 ]; then
            echo "[wait] $(date '+%F %T') active_atc=[${ACTIVE:-无}] avail=${AVAIL}MB (需 ${MEM_MIN_MB}MB)"
        fi
        sleep 30
    done
}

try=1
while [ "$try" -le "$MAX_TRIES" ]; do
    echo "[queue] $(date '+%F %T') 第 $try/$MAX_TRIES 次尝试，等待板卡空闲..."
    wait_idle
    echo "[queue] $(date '+%F %T') 板卡空闲，10s 后启动转换"
    sleep 10
    cd "$MODELS"
    atc --model="rfdetr_nano_ssdd512_acm.onnx" \
        --framework=5 \
        --output="rfdetr_nano_ssdd512_acm" \
        --soc_version=Ascend310B4 \
        --input_shape=input:1,3,512,512 \
        --input_format=NCHW \
        --precision_mode=allow_fp32_to_fp16 \
        --log=error
    rc=$?
    echo "[atc] exit=$rc $(date '+%F %T')"
    if [ -f "$MODELS/rfdetr_nano_ssdd512_acm.om" ]; then
        echo "[queue] rfdetr_nano_ssdd512_acm.om 生成成功"
        ls -lh "$MODELS/rfdetr_nano_ssdd512_acm.om"
        exit 0
    fi
    if [ "$try" -lt "$MAX_TRIES" ]; then
        echo "[queue] 未生成 OM，5 分钟后重试"
        sleep 300
    fi
    try=$((try + 1))
done
echo "[queue] 转换失败（$MAX_TRIES 次尝试均未产出 OM）"
exit 1
