#!/bin/bash
# =============================================================================
# ACM 全量流水线（N1 主实验，2026-11-05 预验证 GO 后定稿）—— queue_m1.sh 之后串行执行
#
# 前置依赖（缺一即退出）:
#   1. queue_m1.sh 已产出 $WS/output_nano_s13/checkpoint_best_total.pth
#      （对照基线；ACM 与 nano_s13 同 seed=13 同数据顺序，差异纯来自 ACM）
#   2. run_upload.py code（新版含 sardetr/ 包 + tools/ghost_attribution.py +
#      tools/fppi_eval.py，train_acm/eval_acm/queue_acm 均依赖 $WS/sardetr）
#   3. run_upload.py ghost（ghost_evalset 四数据目录 -> $WS/ghost_evalset）
#   4. HRSID 零样本泛化（可选，自动探测）: data/hrsID_roboflow 与
#      ghost_evalset/hrs200_* 同时在位才加跑（WITH_HRS=1），否则跳过不报错
#
# 流程（全部幂等，中断重启自动续）:
#   A. 构建 ghost_evalset 的 roboflow 评估布局 rf_ssdd_{clean,inj}（test=46 图，
#      train/valid 软链真实数据集占位；与本地 mini_acm_pipeline.make_rf_layout 等价）
#   B. ACM 训练（M1 配方 512/批8x2/100ep/patience25/seed13 + ACM 默认超参；
#      TRAIN_DONE 标志幂等，中断自动续训 last.ckpt，OOM 重试 3 次）
#   C. eval_acm 双版本推理（每处输出 PV 抑制 + nosuppress 两个 coco_results）:
#      - base(nano_s13 ckpt) / acm 各在 SSDD val+test（正式 mAP，同口径对比）
#      - base/acm 在 rf_ssdd_{clean,inj}（归因 + FPPI 的输入）
#      - [WITH_HRS] base/acm 在 rf_hrs_{clean,inj}（SSDD 训练 -> HRSID 零样本泛化）
#      注: base ckpt 也走 eval_acm.py（strict=False 加载，pv_head 未训为随机
#      输出，但 nosuppress 版 = 纯基线行为，与 mini 预验证口径一致）
#   D. ghost_attribution x4（base 用 nosuppress = 基线部署行为；acm 用 PV 抑制版）
#   E. fppi_eval x13（SSDD 7 组 + HRSID 6 组，conf=0.3，land_cache 跨组复用）
#   F. summarize_acm.py -> $WS/acm_summary.md
#
# 预计时长（12GB 3080Ti 独占）: ACM 训练 ~3h + 推理 ~1h + 后处理 ~10min ≈ 4.5h
# 启动前远程先: bash -n remote/queue_acm.sh（本地无 bash，无法预检语法）
#
# WS/DATA 与 server_config.json 默认值一致（AutoDL 布局）；换平台同步修改。
# =============================================================================
set -u

WS=/root/autodl-tmp/rfdetr_ssdd
DATA=/root/autodl-tmp/data/ssdd_roboflow
DATA_HRS=/root/autodl-tmp/data/hrsID_roboflow
GHOST=$WS/ghost_evalset
EV=$WS/eval_acm
FPPI_OUT=$WS/fppi_acm
LOG_DIR=$WS/logs
QLOG=$LOG_DIR/queue_acm.log
mkdir -p "$LOG_DIR"

PY=""
for cand in /root/miniconda3/bin/python python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then PY=$(command -v "$cand"); break; fi
done
[ -n "$PY" ] || { echo "[queue-acm] 找不到 python 解释器" | tee -a "$QLOG"; exit 1; }

log() { echo "[queue-acm] $(date '+%F %T') $*" | tee -a "$QLOG"; }

# ---- 防重复启动 --------------------------------------------------------------
LOCK="$LOG_DIR/queue_acm.lock"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
    log "另一 queue_acm 实例已在运行（PID $(cat "$LOCK")），退出"; exit 1
fi
if pgrep -af 'train_ssdd\.py|train_acm\.py' | grep -vq pgrep; then
    log "已有训练进程在跑（queue_m1 未结束？本队列应在 M1 之后串行），拒绝启动"; exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# ---- 前置检查 ----------------------------------------------------------------
cd "$WS" || { log "工作区 $WS 不存在。先: python run_upload.py all && python run_train.py setup"; exit 1; }
[ -f remote/train_acm.py ] || { log "缺 remote/train_acm.py。先: python run_upload.py code"; exit 1; }
[ -d sardetr ] || { log "缺 $WS/sardetr（新版 run_upload.py code 会带）。重传: python run_upload.py code"; exit 1; }
[ -f tools/ghost_attribution.py ] || { log "缺 $WS/tools/ghost_attribution.py。重传: python run_upload.py code"; exit 1; }
[ -f "$DATA/train/_annotations.coco.json" ] || { log "缺数据集 $DATA。先: python run_upload.py data"; exit 1; }
[ -f "$GHOST/ssdd_inj/artefacts.json" ] || { log "缺鬼影评测集 $GHOST。先: python run_upload.py ghost"; exit 1; }
[ -f "$WS/output_nano_s13/checkpoint_best_total.pth" ] || \
    { log "缺对照基线 output_nano_s13/checkpoint_best_total.pth。先跑: bash remote/queue_m1.sh"; exit 1; }
nvidia-smi >/dev/null 2>&1 || { log "nvidia-smi 不可用（GPU 驱动/镜像问题）"; exit 1; }

WITH_HRS=0
if [ -f "$DATA_HRS/train/_annotations.coco.json" ] && [ -f "$GHOST/hrs200_inj/artefacts.json" ]; then
    WITH_HRS=1
else
    log "[warn] HRSID 数据/鬼影集不全，跳过跨数据集泛化部分（不影响 SSDD 主实验）"
fi

ACM_OUT=$WS/output_acm_nano_s13
ACM_CKPT=$ACM_OUT/checkpoint_best_total.pth
BASE_CKPT=$WS/output_nano_s13/checkpoint_best_total.pth

# ---- A. ghost_evalset -> roboflow 布局（train/valid 软链占位，test 复制）------
make_rf() {  # $1=rf目录 $2=test源(ghost子目录) $3=占位数据根(供 train/valid 软链)
    local rf=$1 src=$2 ph=$3 n
    [ -f "$rf/test/_annotations.coco.json" ] && return 0
    rm -rf "$rf"; mkdir -p "$rf/test"
    ln -sfn "$ph/train" "$rf/train"
    ln -sfn "$ph/valid" "$rf/valid"
    cp "$src"/*.jpg "$rf/test/"
    cp "$src/_annotations.coco.json" "$rf/test/"
    n=$(ls "$rf/test" | grep -c '\.jpg$')
    log "[rf] $(basename "$rf") test=${n} 张（占位: $ph）"
}

# ---- B. ACM 训练（OOM 重试 3 次；TRAIN_DONE 标志幂等）------------------------
train_acm_impl() {
    local logf="$LOG_DIR/acm_nano_s13.log" try rc
    for try in 1 2 3; do
        log "[acm] 训练第 $try/3 次启动（中断自动续训 last.ckpt）"
        ( cd "$WS" && PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          "$PY" remote/train_acm.py \
            --dataset_dir "$DATA" --output_dir "$ACM_OUT" --num_workers 12 ) >> "$logf" 2>&1
        rc=$?
        [ "$rc" -eq 0 ] && { touch "$ACM_OUT/TRAIN_DONE"; log "[acm] 训练完成"; return 0; }
        if tail -n 60 "$logf" | grep -qiE 'OutOfMemoryError|CUDA out of memory'; then
            log "[acm] OOM 退出，60s 后重试（$try/3）"; sleep 60; continue
        fi
        log "[acm] 非 OOM 失败 rc=$rc，停止重试。查看: $logf"; return "$rc"
    done
    log "[acm] OOM 重试 3 次仍失败"; return 1
}

# ---- C. eval_acm 推理（DONE 标志幂等）----------------------------------------
eval_impl() {  # $1=name $2=ckpt $3=dataset_dir $4=splits(空格分隔)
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

# ---- D. 鬼影归因（幂等: 输出 json 存在跳过）----------------------------------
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

# ---- E. FPPI（幂等: summary.json 存在跳过；land_cache 跨组复用）---------------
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
log "===== ACM 全量流水线开始（python=$PY, WITH_HRS=$WITH_HRS）====="
fail=0

make_rf "$GHOST/rf_ssdd_clean" "$GHOST/ssdd_clean" "$DATA"
make_rf "$GHOST/rf_ssdd_inj"   "$GHOST/ssdd_inj"   "$DATA"
if [ "$WITH_HRS" = "1" ]; then
    make_rf "$GHOST/rf_hrs_clean" "$GHOST/hrs200_clean" "$DATA_HRS"
    make_rf "$GHOST/rf_hrs_inj"   "$GHOST/hrs200_inj"   "$DATA_HRS"
fi

# cv2（fppi_eval 依赖）缺失则装
if ! "$PY" -c "import cv2" >/dev/null 2>&1; then
    log "cv2 缺失，安装 opencv-python-headless"
    "$PY" -m pip install -q opencv-python-headless >> "$QLOG" 2>&1 \
        || { log "opencv 安装失败，FPPI 步骤将失败"; fail=1; }
fi

# B. ACM 训练
if [ -f "$ACM_OUT/TRAIN_DONE" ]; then
    log "[acm] TRAIN_DONE 已存在，跳过训练"
else
    train_acm_impl || { log "ACM 训练失败，后续评估无意义，中止"; exit 1; }
fi

# C. 双版本推理
eval_impl base_main       "$BASE_CKPT" "$DATA" "val test" || fail=1
eval_impl acm_main        "$ACM_CKPT"  "$DATA" "val test" || fail=1
eval_impl base_ssdd_clean "$BASE_CKPT" "$GHOST/rf_ssdd_clean" "test" || fail=1
eval_impl base_ssdd_inj   "$BASE_CKPT" "$GHOST/rf_ssdd_inj"   "test" || fail=1
eval_impl acm_ssdd_clean  "$ACM_CKPT"  "$GHOST/rf_ssdd_clean" "test" || fail=1
eval_impl acm_ssdd_inj    "$ACM_CKPT"  "$GHOST/rf_ssdd_inj"   "test" || fail=1
if [ "$WITH_HRS" = "1" ]; then
    eval_impl base_hrs_clean "$BASE_CKPT" "$GHOST/rf_hrs_clean" "test" || fail=1
    eval_impl base_hrs_inj   "$BASE_CKPT" "$GHOST/rf_hrs_inj"   "test" || fail=1
    eval_impl acm_hrs_clean  "$ACM_CKPT"  "$GHOST/rf_hrs_clean" "test" || fail=1
    eval_impl acm_hrs_inj    "$ACM_CKPT"  "$GHOST/rf_hrs_inj"   "test" || fail=1
fi

# D. 归因（base=nosuppress 基线部署行为；acm=PV 抑制版）
attr_impl attr_ssdd_base "$EV/base_ssdd_inj/coco_results_test_nosuppress.json" \
                         "$EV/base_ssdd_clean/coco_results_test_nosuppress.json" "$GHOST/ssdd_inj" || fail=1
attr_impl attr_ssdd_acm  "$EV/acm_ssdd_inj/coco_results_test.json" \
                         "$EV/acm_ssdd_clean/coco_results_test.json" "$GHOST/ssdd_inj" || fail=1
if [ "$WITH_HRS" = "1" ]; then
    attr_impl attr_hrs_base "$EV/base_hrs_inj/coco_results_test_nosuppress.json" \
                            "$EV/base_hrs_clean/coco_results_test_nosuppress.json" "$GHOST/hrs200_inj" || fail=1
    attr_impl attr_hrs_acm  "$EV/acm_hrs_inj/coco_results_test.json" \
                            "$EV/acm_hrs_clean/coco_results_test.json" "$GHOST/hrs200_inj" || fail=1
fi

# E. FPPI（SSDD 7 组 + HRSID 6 组；base 用 nosuppress，acm 报双版本）
fppi_impl full_base_inj        "$GHOST/ssdd_inj"   "$EV/base_ssdd_inj/coco_results_test_nosuppress.json" || fail=1
fppi_impl full_base_clean      "$GHOST/ssdd_clean" "$EV/base_ssdd_clean/coco_results_test_nosuppress.json" || fail=1
fppi_impl full_acm_inj_nosup   "$GHOST/ssdd_inj"   "$EV/acm_ssdd_inj/coco_results_test_nosuppress.json" || fail=1
fppi_impl full_acm_inj         "$GHOST/ssdd_inj"   "$EV/acm_ssdd_inj/coco_results_test.json" || fail=1
fppi_impl full_acm_clean_nosup "$GHOST/ssdd_clean" "$EV/acm_ssdd_clean/coco_results_test_nosuppress.json" || fail=1
fppi_impl full_acm_clean       "$GHOST/ssdd_clean" "$EV/acm_ssdd_clean/coco_results_test.json" || fail=1
if [ "$WITH_HRS" = "1" ]; then
    fppi_impl hrs_base_inj        "$GHOST/hrs200_inj"   "$EV/base_hrs_inj/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_base_clean      "$GHOST/hrs200_clean" "$EV/base_hrs_clean/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_acm_inj_nosup   "$GHOST/hrs200_inj"   "$EV/acm_hrs_inj/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_acm_inj         "$GHOST/hrs200_inj"   "$EV/acm_hrs_inj/coco_results_test.json" || fail=1
    fppi_impl hrs_acm_clean_nosup "$GHOST/hrs200_clean" "$EV/acm_hrs_clean/coco_results_test_nosuppress.json" || fail=1
    fppi_impl hrs_acm_clean       "$GHOST/hrs200_clean" "$EV/acm_hrs_clean/coco_results_test.json" || fail=1
fi

# F. 汇总
log "[summary] 生成 acm_summary.md"
( cd "$WS" && "$PY" remote/summarize_acm.py --ws "$WS" --data "$DATA" \
    --out "$WS/acm_summary.md" ) >> "$QLOG" 2>&1 || { log "[summary] 失败"; fail=1; }

log "===== ACM 全量流水线结束（fail=$fail）====="
log "产物: $ACM_OUT/（ckpt+训练日志） $EV/（推理+归因） $FPPI_OUT/（FPPI） $WS/acm_summary.md"
[ "$fail" -eq 0 ] && log "全部完成。关键结论看 $WS/acm_summary.md；本地取回后填 kimipaper/02 表1/表2"
exit "$fail"
