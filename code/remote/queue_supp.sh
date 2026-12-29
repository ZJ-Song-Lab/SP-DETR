#!/bin/bash
# =============================================================================
# ACM 补强队列（多种子 s23/s7）—— queue_acm.sh 之后串行执行
#
# 目的（论文 Route A 缺口①）: ACM 主实验目前只有 seed=13 一组，审稿高危。
# 本队列对 S∈{23,7} 完整复刻 queue_acm.sh 流程:
#   ACM 训练(--seed S, 与 output_nano_sS 同种子对照) -> 10 组 eval ->
#   4 组归因 -> 12 组 FPPI，全部幂等（TRAIN_DONE/DONE/文件存在即跳过）。
# 末尾 supp_summary.py 汇总 3 种子(13 用既有无后缀产物) mean±std -> $WS/supp_summary.md
# 全部成功 touch $WS/SUPP_DONE。
#
# 前置: queue_m1.sh（6 组基线 ckpt）与 queue_acm.sh（rf 布局 + s13 产物）已完成。
# 预计: 每种子训练 ~3h + 推理/后处理 ~1h，两种子共 ~8h（12GB 3080Ti）。
# =============================================================================
set -u

WS=/root/autodl-tmp/rfdetr_ssdd
DATA=/root/autodl-tmp/data/ssdd_roboflow
GHOST=$WS/ghost_evalset
EV=$WS/eval_acm
FPPI_OUT=$WS/fppi_acm
LOG_DIR=$WS/logs
QLOG=$LOG_DIR/queue_supp.log
SEEDS="23 7"
mkdir -p "$LOG_DIR"

PY=""
for cand in /root/miniconda3/bin/python python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then PY=$(command -v "$cand"); break; fi
done
[ -n "$PY" ] || { echo "[supp] 找不到 python" | tee -a "$QLOG"; exit 1; }

log() { echo "[supp] $(date '+%F %T') $*" | tee -a "$QLOG"; }

# ---- 防重复启动 --------------------------------------------------------------
LOCK="$LOG_DIR/queue_supp.lock"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
    log "另一 queue_supp 实例在运行（PID $(cat "$LOCK")），退出"; exit 1
fi
if pgrep -af 'train_ssdd\.py|train_acm\.py' | grep -vq pgrep; then
    log "已有训练进程在跑，拒绝启动"; exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# ---- 前置检查 ----------------------------------------------------------------
cd "$WS" || { log "工作区 $WS 不存在"; exit 1; }
for f in remote/train_acm.py remote/eval_acm.py tools/ghost_attribution.py tools/fppi_eval.py \
         "$GHOST/rf_ssdd_clean/test/_annotations.coco.json" "$GHOST/rf_hrs_inj/artefacts.json"; do
    [ -f "$f" ] || { log "缺 $f"; exit 1; }
done
"$PY" -c "import cv2" >/dev/null 2>&1 || "$PY" -m pip install -q opencv-python-headless >> "$QLOG" 2>&1
nvidia-smi >/dev/null 2>&1 || { log "GPU 不可用"; exit 1; }

# ---- 函数（与 queue_acm.sh 同构，仅 name 带种子后缀）--------------------------
make_rf() {  # 幂等：已存在直接返回
    local rf=$1 src=$2 ph=$3 n
    [ -f "$rf/test/_annotations.coco.json" ] && return 0
    rm -rf "$rf"; mkdir -p "$rf/test"
    ln -sfn "$ph/train" "$rf/train"; ln -sfn "$ph/valid" "$rf/valid"
    cp "$src"/*.jpg "$rf/test/"; cp "$src/_annotations.coco.json" "$rf/test/"
    n=$(ls "$rf/test" | grep -c '\.jpg$'); log "[rf] $(basename "$rf") test=${n}"
}

train_acm_impl() {  # $1=seed
    local S=$1 out="$WS/output_acm_nano_s$1" logf="$LOG_DIR/acm_nano_s$1.log" try rc
    for try in 1 2 3; do
        log "[acm-s$S] 训练第 $try/3 次启动（续训 last.ckpt）"
        ( cd "$WS" && PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          "$PY" remote/train_acm.py \
            --dataset_dir "$DATA" --output_dir "$out" --seed "$S" --num_workers 12 ) >> "$logf" 2>&1
        rc=$?
        [ "$rc" -eq 0 ] && { touch "$out/TRAIN_DONE"; log "[acm-s$S] 训练完成"; return 0; }
        if tail -n 60 "$logf" | grep -qiE 'OutOfMemoryError|CUDA out of memory'; then
            log "[acm-s$S] OOM，60s 后重试"; sleep 60; continue
        fi
        log "[acm-s$S] 非 OOM 失败 rc=$rc。查看: $logf"; return "$rc"
    done
    return 1
}

eval_impl() {  # $1=name $2=ckpt $3=dataset_dir $4=splits
    local name=$1 ckpt=$2 ds=$3 splits=$4
    local out="$EV/$name" logf="$LOG_DIR/eval_$name.log" rc
    [ -f "$out/DONE" ] && { log "[eval:$name] 已完成，跳过"; return 0; }
    log "[eval:$name] 开始（splits=$splits）"
    ( cd "$WS" && "$PY" remote/eval_acm.py \
        --dataset_dir "$ds" --output_dir "$out" --ckpt "$ckpt" \
        --variant nano --resolution 512 --batch_size 8 --num_workers 12 \
        --splits $splits ) > "$logf" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && { [ -f "$out/coco_results_test.json" ] || [ -f "$out/coco_results_val.json" ]; }; then
        touch "$out/DONE"; log "[eval:$name] 完成"; return 0
    fi
    log "[eval:$name] 失败 rc=$rc。查看: $logf"; return "$rc"
}

attr_impl() {  # $1=name $2=dt_inj $3=dt_clean $4=ghost子目录
    local name=$1 dt=$2 dtc=$3 g=$4 rc
    local out="$EV/$name.json" logf="$LOG_DIR/$name.log"
    [ -f "$out" ] && { log "[attr:$name] 已存在，跳过"; return 0; }
    log "[attr:$name] 开始"
    ( cd "$WS" && "$PY" tools/ghost_attribution.py \
        --gt "$g/_annotations.coco.json" --dt "$dt" --dt_clean "$dtc" \
        --arts "$g/artefacts.json" --out "$out" --conf 0.3 ) > "$logf" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && { log "[attr:$name] 完成"; return 0; }
    log "[attr:$name] 失败 rc=$rc。查看: $logf"; return "$rc"
}

fppi_impl() {  # $1=name $2=ghost子目录 $3=dt
    local name=$1 g=$2 dt=$3 rc
    local out="$FPPI_OUT/$name" logf="$LOG_DIR/fppi_$name.log"
    [ -f "$out/summary.json" ] && { log "[fppi:$name] 已存在，跳过"; return 0; }
    log "[fppi:$name] 开始"
    ( cd "$WS" && "$PY" tools/fppi_eval.py \
        --gt "$g/_annotations.coco.json" --dt "$dt" --img_dir "$g" \
        --out "$out" --conf 0.3 --cache "$WS/land_cache.json" ) > "$logf" 2>&1
    rc=$?
    [ "$rc" -eq 0 ] && [ -f "$out/summary.json" ] && { log "[fppi:$name] 完成"; return 0; }
    log "[fppi:$name] 失败 rc=$rc。查看: $logf"; return "$rc"
}

# ---- 主流程 ------------------------------------------------------------------
log "===== ACM 补强队列开始（python=$PY, seeds=$SEEDS）====="
fail=0

make_rf "$GHOST/rf_ssdd_clean" "$GHOST/ssdd_clean" "$DATA"
make_rf "$GHOST/rf_ssdd_inj"   "$GHOST/ssdd_inj"   "$DATA"
make_rf "$GHOST/rf_hrs_clean"  "$GHOST/hrs200_clean" /root/autodl-tmp/data/hrsID_roboflow
make_rf "$GHOST/rf_hrs_inj"    "$GHOST/hrs200_inj"   /root/autodl-tmp/data/hrsID_roboflow

for S in $SEEDS; do
    ACM_OUT=$WS/output_acm_nano_s$S
    ACM_CKPT=$ACM_OUT/checkpoint_best_total.pth
    BASE_CKPT=$WS/output_nano_s$S/checkpoint_best_total.pth
    [ -f "$BASE_CKPT" ] || { log "[s$S] 缺基线 ckpt $BASE_CKPT，跳过该种子"; fail=1; continue; }

    # B. ACM 训练
    if [ -f "$ACM_OUT/TRAIN_DONE" ]; then
        log "[acm-s$S] TRAIN_DONE 已存在，跳过训练"
    else
        train_acm_impl "$S" || { log "[acm-s$S] 训练失败，跳过该种子评估"; fail=1; continue; }
    fi

    # C. 10 组 eval
    eval_impl base_main_s$S      "$BASE_CKPT" "$DATA" "val test" || fail=1
    eval_impl acm_main_s$S       "$ACM_CKPT"  "$DATA" "val test" || fail=1
    eval_impl base_ssdd_clean_s$S "$BASE_CKPT" "$GHOST/rf_ssdd_clean" "test" || fail=1
    eval_impl base_ssdd_inj_s$S   "$BASE_CKPT" "$GHOST/rf_ssdd_inj"   "test" || fail=1
    eval_impl acm_ssdd_clean_s$S  "$ACM_CKPT"  "$GHOST/rf_ssdd_clean" "test" || fail=1
    eval_impl acm_ssdd_inj_s$S    "$ACM_CKPT"  "$GHOST/rf_ssdd_inj"   "test" || fail=1
    eval_impl base_hrs_clean_s$S  "$BASE_CKPT" "$GHOST/rf_hrs_clean" "test" || fail=1
    eval_impl base_hrs_inj_s$S    "$BASE_CKPT" "$GHOST/rf_hrs_inj"   "test" || fail=1
    eval_impl acm_hrs_clean_s$S   "$ACM_CKPT"  "$GHOST/rf_hrs_clean" "test" || fail=1
    eval_impl acm_hrs_inj_s$S     "$ACM_CKPT"  "$GHOST/rf_hrs_inj"   "test" || fail=1

    # D. 4 组归因（base=nosuppress；acm=PV 抑制版）
    attr_impl attr_ssdd_base_s$S "$EV/base_ssdd_inj_s$S/coco_results_test_nosuppress.json" \
                              "$EV/base_ssdd_clean_s$S/coco_results_test_nosuppress.json" "$GHOST/ssdd_inj" || fail=1
    attr_impl attr_ssdd_acm_s$S  "$EV/acm_ssdd_inj_s$S/coco_results_test.json" \
                              "$EV/acm_ssdd_clean_s$S/coco_results_test.json" "$GHOST/ssdd_inj" || fail=1
    attr_impl attr_hrs_base_s$S  "$EV/base_hrs_inj_s$S/coco_results_test_nosuppress.json" \
                              "$EV/base_hrs_clean_s$S/coco_results_test_nosuppress.json" "$GHOST/hrs200_inj" || fail=1
    attr_impl attr_hrs_acm_s$S   "$EV/acm_hrs_inj_s$S/coco_results_test.json" \
                              "$EV/acm_hrs_clean_s$S/coco_results_test.json" "$GHOST/hrs200_inj" || fail=1

    # E. 12 组 FPPI
    fppi_impl full_base_inj_s$S        "$GHOST/ssdd_inj"   "$EV/base_ssdd_inj_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl full_base_clean_s$S      "$GHOST/ssdd_clean" "$EV/base_ssdd_clean_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl full_acm_inj_nosup_s$S   "$GHOST/ssdd_inj"   "$EV/acm_ssdd_inj_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl full_acm_inj_s$S         "$GHOST/ssdd_inj"   "$EV/acm_ssdd_inj_s$S/coco_results_test.json" || fail=1
    fppi_impl full_acm_clean_nosup_s$S "$GHOST/ssdd_clean" "$EV/acm_ssdd_clean_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl full_acm_clean_s$S       "$GHOST/ssdd_clean" "$EV/acm_ssdd_clean_s$S/coco_results_test.json" || fail=1
    fppi_impl hrs_base_inj_s$S         "$GHOST/hrs200_inj"   "$EV/base_hrs_inj_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_base_clean_s$S       "$GHOST/hrs200_clean" "$EV/base_hrs_clean_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_acm_inj_nosup_s$S    "$GHOST/hrs200_inj"   "$EV/acm_hrs_inj_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_acm_inj_s$S          "$GHOST/hrs200_inj"   "$EV/acm_hrs_inj_s$S/coco_results_test.json" || fail=1
    fppi_impl hrs_acm_clean_nosup_s$S  "$GHOST/hrs200_clean" "$EV/acm_hrs_clean_s$S/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_acm_clean_s$S        "$GHOST/hrs200_clean" "$EV/acm_hrs_clean_s$S/coco_results_test.json" || fail=1
done

# F. 汇总（3 种子 mean±std，s13 用既有无后缀产物）
log "[summary] 生成 supp_summary.md"
( cd "$WS" && "$PY" remote/supp_summary.py --ws "$WS" --data "$DATA" \
    --seeds 13 23 7 --out "$WS/supp_summary.md" ) >> "$QLOG" 2>&1 || { log "[summary] 失败"; fail=1; }

log "===== ACM 补强队列结束（fail=$fail）====="
if [ "$fail" -eq 0 ]; then
    touch "$WS/SUPP_DONE"
    log "全部完成（SUPP_DONE 已置位）。看 $WS/supp_summary.md"
else
    log "有失败项，未置 SUPP_DONE。查看各步日志: $LOG_DIR/"
fi
exit "$fail"
