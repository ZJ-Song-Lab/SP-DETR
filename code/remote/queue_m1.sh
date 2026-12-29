#!/bin/bash
# =============================================================================
# M1 补齐队列 —— 租新 GPU 实例后串行补齐 M1 基线缺口（由 run_train.py queue 启动）
#
# 背景（2026-11-02 核实）：旧 3080Ti 实例上五组 N/S 训练其实已全部正常完成
#   （nano_s7 100ep 跑满；nano_s13@68 / nano_s23@65 / small_s7@50 / small_s13@65
#    均为 rfdetr early stopping 正常终止，min_delta=0.001 数值复算吻合）。
# 实例释放后：
#   - nano_s13 / nano_s23 / small_s13 的 checkpoint 全部丢失 -> 本队列重跑（恢复 ckpt + eval）
#   - small_s23 本地无任何产物（旧实例未跑成；M1 六组 = N/S x 3 seed 的第 6 组）-> 本队列重跑
#   - nano_s7 / small_s7 幸存 checkpoint 已由 run_upload.py checkpoints 上传 -> 只补 eval
#   - base_s7 是 1-epoch 权宜产物（metrics.csv 仅 1 行），默认不跑；
#     INCLUDE_BASE=1 时全量重训（run_train.py queue --with-base）
#
# 训练参数与 2026-10-30 原始组完全一致（remote_artifacts/logs/*.log 头部可核）：
#   resolution=512，batch 8 x grad_accum 2（有效批 16），lr=lr_encoder=1e-4，
#   多尺度 per_batch+expanded（默认开），early_stopping_patience=25，epochs<=100。
#   注意：这不是 train_ssdd.py 的默认值（672 / 4x4），勿改。
#
# 幂等性：eval_results.json 存在 -> 整组跳过；checkpoint_best_total.pth 存在 ->
#   跳过训练只 eval；训练中断后重启队列会自动续训 last.ckpt。
# 预计时长（12GB 3080Ti 独占）：nano 约 2.5h/组、small 约 3h/组，四组重跑共约 11h；
#   INCLUDE_BASE=1 再加约 5-6h（base@672 单 epoch 更慢）。
#
# WS/DATA 与 server_config.json 默认值一致（AutoDL 布局）；换平台时同步修改。
# =============================================================================
set -u

WS=/root/autodl-tmp/rfdetr_ssdd
DATA=/root/autodl-tmp/data/ssdd_roboflow
LOG_DIR=$WS/logs
QLOG=$LOG_DIR/queue_m1.log
mkdir -p "$LOG_DIR"

PY=""
for cand in /root/miniconda3/bin/python python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then PY=$(command -v "$cand"); break; fi
done
[ -n "$PY" ] || { echo "[queue] $(date '+%F %T') 找不到 python 解释器" | tee -a "$QLOG"; exit 1; }

log() { echo "[queue] $(date '+%F %T') $*" | tee -a "$QLOG"; }

# ---- 训练（OOM 重试 3 次；train_ssdd.py 自动续训 last.ckpt） --------
train_impl() {  # $1=name $2=variant $3=seed $4=res $5=bs $6=accum $7=epochs $8=patience
    local name=$1 variant=$2 seed=$3 res=$4 bs=$5 accum=$6 epochs=$7 patience=$8
    local out="$WS/output_$name" logf="$LOG_DIR/$name.log" try rc
    for try in 1 2 3; do
        log "[$name] 训练第 $try/3 次启动（中断会自动续训 last.ckpt）"
        ( cd "$WS" && PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          "$PY" remote/train_ssdd.py \
            --dataset_dir "$DATA" --output_dir "$out" \
            --variant "$variant" --resolution "$res" --epochs "$epochs" \
            --batch_size "$bs" --grad_accum_steps "$accum" --num_workers 12 \
            --lr 1e-4 --lr_encoder 1e-4 --seed "$seed" \
            --early_stopping_patience "$patience" ) >> "$logf" 2>&1
        rc=$?
        [ "$rc" -eq 0 ] && { log "[$name] 训练完成"; return 0; }
        if tail -n 60 "$logf" | grep -qiE 'OutOfMemoryError|CUDA out of memory'; then
            log "[$name] OOM 退出，60s 后重试（$try/3）"; sleep 60; continue
        fi
        log "[$name] 非 OOM 失败 rc=$rc，停止重试。查看: $logf"; return "$rc"
    done
    log "[$name] OOM 重试 3 次仍失败"; return 1
}

# ---- eval（val+test，写 output_$name/eval_results.json）---------------------
eval_group() {  # $1=name $2=variant $3=res
    local name=$1 variant=$2 res=$3
    local out="$WS/output_$name" logf="$LOG_DIR/${name}_eval.log" rc
    log "[$name] eval（val+test）开始"
    ( cd "$WS" && "$PY" remote/eval_ssdd.py \
        --dataset_dir "$DATA" --output_dir "$out" \
        --variant "$variant" --resolution "$res" ) > "$logf" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && [ -f "$out/eval_results.json" ]; then
        log "[$name] eval 完成 -> $out/eval_results.json"; return 0
    fi
    log "[$name] eval 失败 rc=$rc。查看: $logf"; return "$rc"
}

# ---- N/S 单组主流程（$4=1 允许重跑；$4=0 幸存组只 eval，缺 ckpt 即报错）------
run_ns() {  # $1=name $2=variant $3=seed $4=allow_train
    local name=$1 variant=$2 seed=$3 allow=$4
    local out="$WS/output_$name"
    if [ -f "$out/eval_results.json" ]; then
        log "[$name] eval_results.json 已存在，整组跳过"; return 0
    fi
    if [ -f "$out/checkpoint_best_total.pth" ]; then
        log "[$name] checkpoint_best_total.pth 已存在，跳过训练，直接 eval"
    elif [ "$allow" = "1" ]; then
        train_impl "$name" "$variant" "$seed" 512 8 2 100 25 || return 1
    else
        log "[$name] 缺 checkpoint_best_total.pth 且为幸存组（不允许重训）。先: python run_upload.py checkpoints"
        return 1
    fi
    eval_group "$name" "$variant" 512
}

# ---- base 组（默认跳过；INCLUDE_BASE=1 时全量重训 672 / 4x4 / 80ep / p20）----
run_base() {
    local out="$WS/output_base_s7"
    if [ -f "$out/eval_results.json" ]; then
        log "[base_s7] eval_results.json 已存在，跳过"; return 0
    fi
    if [ ! -f "$out/checkpoint_best_total.pth" ]; then
        train_impl base_s7 base 7 672 4 4 80 20 || return 1
    else
        log "[base_s7] checkpoint_best_total.pth 已存在，跳过训练"
    fi
    eval_group base_s7 base 672
}

# ---- 防重复启动 --------------------------------------------------------------
LOCK="$LOG_DIR/queue_m1.lock"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
    log "另一队列实例已在运行（PID $(cat "$LOCK")），退出"; exit 1
fi
if pgrep -af 'train_ssdd\.py' | grep -vq pgrep; then
    log "已有 train_ssdd.py 训练进程在运行，拒绝启动"; exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# ---- 前置检查 ----------------------------------------------------------------
cd "$WS" || { log "工作区 $WS 不存在。先: python run_upload.py all && python run_train.py setup"; exit 1; }
[ -f remote/train_ssdd.py ] || { log "缺 $WS/remote/train_ssdd.py。先: python run_upload.py code"; exit 1; }
[ -f "$DATA/train/_annotations.coco.json" ] || { log "缺数据集 $DATA。先: python run_upload.py data"; exit 1; }
nvidia-smi >/dev/null 2>&1 || { log "nvidia-smi 不可用（GPU 驱动/镜像问题）"; exit 1; }

# ---- 主流程（四组重跑在前，两组幸存 eval 在后）--------------------------------
log "===== M1 补齐队列开始（python=$PY，INCLUDE_BASE=${INCLUDE_BASE:-0}）====="
fail=0
run_ns nano_s13  nano  13 1 || fail=1
run_ns nano_s23  nano  23 1 || fail=1
run_ns small_s13 small 13 1 || fail=1
run_ns small_s23 small 23 1 || fail=1
run_ns nano_s7   nano   7 0 || fail=1
run_ns small_s7  small  7 0 || fail=1
if [ "${INCLUDE_BASE:-0}" = "1" ]; then
    run_base || fail=1
fi

log "===== M1 补齐队列结束（fail=$fail）====="
log "各组 eval 状态:"
for g in nano_s13 nano_s23 small_s13 small_s23 nano_s7 small_s7 base_s7; do
    if [ -f "$WS/output_$g/eval_results.json" ]; then
        log "  $g: eval done"
    else
        log "  $g: 未完成"
    fi
done
[ "$fail" -eq 0 ] && log "全部完成。本地取回: python run_train.py download-m1"
exit "$fail"
