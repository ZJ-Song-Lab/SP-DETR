#!/bin/bash
# M1 SSDD-512 ONNX -> OM 排队转换脚本 v2（板上 nohup 运行）
# 背景：板为共享环境且仅 3.4GB 内存——
#   1) 放行条件改为"无活跃 ATC + 可用内存 >= 2200MB"：
#      2026-11-03 发现他人一 ATC 已挂死 5h（CPU 0.6%、日志 4.8h 无输出、仅占 17MB），
#      等其退出会永远卡住；按 pgrep 全清的老逻辑（atc_sfra_queue.sh）不可用；
#   2) 活跃判定 = atc.bin 且 CPU% > 2（挂死进程 0.6% 不阻塞我们）；
#   3) TE_PARALLEL_COMPILER=2：默认 8 个 TBE worker 各 ~250MB 会吃满内存，
#      限 2 个省 ~1.5GB，代价是转换变慢；
#   4) 共享 pylibs 的 numpy 曾被覆盖升级为 2.x 致 ATC EC0010（np.float_ removed）
#      → PYTHONPATH 优先挂私有 pylibs_np1（numpy 1.26.4）。
# 模型：M1 微调 best 权重导出的 512x512 静态 ONNX（nano_s13 / small_s23）
# 失败自动重试（最多 3 次，重试前等 5 分钟）。
# 日志：/root/atlas_exp/atc_m1_512.log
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
        # 活跃他人 ATC：atc.bin 且 CPU% > 2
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

convert_one() {
    local ONNX="$1"
    local OUT="$2"
    local try=1
    while [ "$try" -le "$MAX_TRIES" ]; do
        echo "[queue] $(date '+%F %T') $ONNX 第 $try/$MAX_TRIES 次尝试，等待板卡空闲..."
        wait_idle
        echo "[queue] $(date '+%F %T') 板卡空闲，10s 后启动 $ONNX 转换 (TE_PARALLEL_COMPILER=$TE_PARALLEL_COMPILER)"
        sleep 10
        free -h

        cd "$MODELS"
        atc --model="$ONNX" \
            --framework=5 \
            --output="$OUT" \
            --soc_version=Ascend310B4 \
            --input_shape=input:1,3,512,512 \
            --input_format=NCHW \
            --precision_mode=allow_fp32_to_fp16 \
            --log=error
        rc=$?
        echo "[atc] $ONNX try=$try exit=$rc $(date '+%F %T')"
        if [ -f "${MODELS}/${OUT}.om" ]; then
            echo "[queue] ${OUT}.om 生成成功"
            return 0
        fi
        if [ "$try" -lt "$MAX_TRIES" ]; then
            echo "[queue] 未生成 OM，5 分钟后重试"
            sleep 300
        fi
        try=$((try + 1))
    done
    return 1
}

FAIL=0
convert_one "rfdetr_nano_ssdd512_m1.onnx"  "rfdetr_nano_ssdd512_m1"  || FAIL=1
convert_one "rfdetr_small_ssdd512_m1.onnx" "rfdetr_small_ssdd512_m1" || FAIL=1

ls -lh rfdetr_*_ssdd512_m1.om 2>/dev/null
echo "[done] $(date '+%F %T') fail=$FAIL"
