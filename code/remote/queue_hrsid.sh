#!/bin/bash
# =============================================================================
# HRSID 基线队列 —— M1 主实验二（近岸场景多、小目标 54.6%，论文表 1）
#
# 数据：hrsID_roboflow.tar.gz 由 run_upload.py data 上传并解压到
#   /root/autodl-tmp/data/hrsID_roboflow（train 3283/valid 359/test 1962，800x800）
#
# 训练参数与 SSDD M1 组完全一致（仅换数据集）：nano@512，batch 8 x grad_accum 2
#   （有效批 16），lr=lr_encoder=1e-4，多尺度 per_batch+expanded，patience=25。
#   HRSID train 3283 图（SSDD 的 ~3.5 倍），nano@512 约 320s/ep，
#   100ep + early-stop 预计 6-9h（3080Ti 12GB 独占）。
#
# 幂等：eval_results.json 存在 -> 整组跳过；中断重启自动续训 last.ckpt。
# WS/DATA 与 server_config.json 默认值一致（AutoDL 布局）；换平台时同步修改。
# =============================================================================
set -u

WS=/root/autodl-tmp/rfdetr_ssdd
DATA=/root/autodl-tmp/data/hrsID_roboflow
LOG_DIR=$WS/logs
QLOG=$LOG_DIR/queue_hrsid.log
mkdir -p "$LOG_DIR"

PY=""
for cand in /root/miniconda3/bin/python python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then PY=$(command -v "$cand"); break; fi
done
[ -n "$PY" ] || { echo "[queue] $(date '+%F %T') 找不到 python 解释器" | tee -a "$QLOG"; exit 1; }

log() { echo "[queue] $(date '+%F %T') $*" | tee -a "$QLOG"; }

# ---- 训练（OOM 重试 3 次；train_ssdd.py 自动续训 last.ckpt） --------
train_impl() {  # $1=name $2=variant $3=seed
    local name=$1 variant=$2 seed=$3
    local out="$WS/output_$name" logf="$LOG_DIR/$name.log" try rc
    for try in 1 2 3; do
        log "[$name] 训练第 $try/3 次启动（中断会自动续训 last.ckpt）"
        ( cd "$WS" && PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          "$PY" remote/train_ssdd.py \
            --dataset_dir "$DATA" --output_dir "$out" \
            --variant "$variant" --resolution 512 --epochs 100 \
            --batch_size 8 --grad_accum_steps 2 --num_workers 12 \
            --lr 1e-4 --lr_encoder 1e-4 --seed "$seed" \
            --early_stopping_patience 25 ) >> "$logf" 2>&1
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
eval_group() {  # $1=name $2=variant
    local name=$1 variant=$2
    local out="$WS/output_$name" logf="$LOG_DIR/${name}_eval.log" rc
    log "[$name] eval（val+test）开始"
    ( cd "$WS" && "$PY" remote/eval_ssdd.py \
        --dataset_dir "$DATA" --output_dir "$out" \
        --variant "$variant" --resolution 512 ) > "$logf" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && [ -f "$out/eval_results.json" ]; then
        log "[$name] eval 完成 -> $out/eval_results.json"; return 0
    fi
    log "[$name] eval 失败 rc=$rc。查看: $logf"; return "$rc"
}

run_group() {  # $1=name $2=variant $3=seed
    local name=$1 variant=$2 seed=$3
    local out="$WS/output_$name"
    if [ -f "$out/eval_results.json" ]; then
        log "[$name] eval_results.json 已存在，整组跳过"; return 0
    fi
    if [ ! -f "$out/checkpoint_best_total.pth" ]; then
        train_impl "$name" "$variant" "$seed" || return 1
    else
        log "[$name] checkpoint_best_total.pth 已存在，跳过训练"
    fi
    eval_group "$name" "$variant"
}

# ---- 防重复启动 --------------------------------------------------------------
LOCK="$LOG_DIR/queue_hrsid.lock"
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

# ---- 主流程（先跑主基线 s7；S 变体/多 seed 后续按 §3.1 模式扩展）--------------
log "===== HRSID 基线队列开始（python=$PY）====="
fail=0
run_group hrsid_nano_s7 nano 7 || fail=1

log "===== HRSID 基线队列结束（fail=$fail）====="
[ -f "$WS/output_hrsid_nano_s7/eval_results.json" ] && log "  hrsid_nano_s7: eval done" || log "  hrsid_nano_s7: 未完成"
[ "$fail" -eq 0 ] && log "全部完成。取回: python run_train.py download-hrsid"
exit "$fail"
