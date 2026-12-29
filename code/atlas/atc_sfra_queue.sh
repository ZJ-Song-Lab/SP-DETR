#!/bin/bash
# SFRA ONNX -> OM 排队转换脚本（板上 nohup 运行）
# 背景：板为共享环境——
#   1) 其他用户 ATC 占用内存时强行并行转换会 OOM → 每次尝试前轮询等其退出；
#   2) 共享 pylibs 的 numpy 曾被覆盖升级为 2.x，致 ATC EC0010（np.float_ removed）
#      → PYTHONPATH 优先挂私有 pylibs_np1（numpy 1.26.4），与对方互不干扰。
# 失败自动重试（最多 3 次，重试前等 5 分钟避开对方 ATC 窗口）。
# 日志：/root/atlas_exp/atc_sfra.log
set -u

MODELS=/root/atlas_exp/models
ONNX="$MODELS/rfdetr-nano-sfra.onnx"
OUT="$MODELS/rfdetr-nano-sfra"
MAX_TRIES=3

# 注意：set_env.sh 会引用未定义变量，须在 set +u 下 source，否则脚本静默退出
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
# 私有 numpy 1.26.4 优先（ATC/TBE 依赖 np.float_），其余 TBE 依赖仍在共享 pylibs
export PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:${PYTHONPATH:-}

try=1
while [ "$try" -le "$MAX_TRIES" ]; do
    echo "[queue] $(date '+%F %T') 第 $try/$MAX_TRIES 次尝试，等待其他用户 ATC 退出..."
    while pgrep -f 'atc.bin' >/dev/null 2>&1; do
        sleep 30
    done
    echo "[queue] $(date '+%F %T') ATC 已空闲，10s 后启动 SFRA 转换"
    sleep 10
    free -h

    cd "$MODELS"
    atc --model="$ONNX" \
        --framework=5 \
        --output="$OUT" \
        --soc_version=Ascend310B4 \
        --input_shape=input:1,3,384,384 \
        --input_format=NCHW \
        --precision_mode=allow_fp32_to_fp16 \
        --log=error
    rc=$?
    echo "[atc] try=$try exit=$rc $(date '+%F %T')"
    if [ -f "${OUT}.om" ]; then
        echo "[queue] OM 生成成功"
        break
    fi
    if [ "$try" -lt "$MAX_TRIES" ]; then
        echo "[queue] 未生成 OM，5 分钟后重试"
        sleep 300
    fi
    try=$((try + 1))
done

ls -lh "${OUT}.om" 2>/dev/null
echo "[done] $(date '+%F %T')"
