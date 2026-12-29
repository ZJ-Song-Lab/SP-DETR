#!/bin/bash
# =============================================================================
# ACM 训练侧内部消融队列 —— queue_supp.sh 之后串行执行（论文 4.5 节表 3-扩展）
#
# 四组配置（全部 seed=13，与主实验同种子配对）:
#   injonly: --acm_inject_only       注入照常但伪影标签置空（无联合辅助列，
#                                    伪影当背景负样本；pv_weight 自动 0）
#   nopv:    --acm_pv_weight 0       联合匹配 + 伪影标签齐全，但无 PV 头监督
#   lam05:   --acm_lam_art 0.5       伪影列代价乘子减半
#   lam20:   --acm_lam_art 2.0       伪影列代价乘子加倍
#
# 每组: 训练 -> 3 组 eval（main test / ssdd_inj / ssdd_clean）-> 归因 -> FPPI。
# 归因/FPPI 双口径:
#   nosup（未抑制版，全部 4 组）:  隔离训练侧效应，跨配置可比；
#   sup  （PV 抑制版，仅 lam05/lam20，PV 头已训练）: 配合推理侧抑制。
#   injonly/nopv 的 PV 头未受监督，sup 版为随机输出，不采。
# 末尾 ablation_summary.py 汇总（含 base/acm s13 参照行）-> $WS/ablation_summary.md
# 全部成功 touch $WS/ABL_DONE。
#
# 前置: queue_acm.sh（s13 基线 + ACM 产物 + rf 布局）已完成；
#       本地补丁版 sardetr/data/acm_inject.py、sardetr/training/acm_setup.py、
#       remote/train_acm.py 已上传（含 drop_artefact_labels / --acm_inject_only）。
# 预计: 每组训练 ~3h + 推理 ~0.5h，四组共 ~14h（12GB 3080Ti）。
# =============================================================================
set -u

WS=/root/autodl-tmp/rfdetr_ssdd
DATA=/root/autodl-tmp/data/ssdd_roboflow
GHOST=$WS/ghost_evalset
EV=$WS/eval_acm
FPPI_OUT=$WS/fppi_acm
LOG_DIR=$WS/logs
QLOG=$LOG_DIR/queue_abl.log
SEED=13
mkdir -p "$LOG_DIR"

PY=""
for cand in /root/miniconda3/bin/python python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then PY=$(command -v "$cand"); break; fi
done
[ -n "$PY" ] || { echo "[abl] 找不到 python" | tee -a "$QLOG"; exit 1; }

log() { echo "[abl] $(date '+%F %T') $*" | tee -a "$QLOG"; }

# ---- 防重复启动 --------------------------------------------------------------
LOCK="$LOG_DIR/queue_abl.lock"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
    log "另一 queue_abl 实例在运行（PID $(cat "$LOCK")），退出"; exit 1
fi
if pgrep -af 'train_ssdd\.py|train_acm\.py' | grep -vq pgrep; then
    log "已有训练进程在跑，拒绝启动"; exit 1
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# ---- 前置检查 ----------------------------------------------------------------
cd "$WS" || { log "工作区 $WS 不存在"; exit 1; }
for f in remote/train_acm.py remote/eval_acm.py remote/ablation_summary.py \
         tools/ghost_attribution.py tools/fppi_eval.py \
         "$GHOST/rf_ssdd_clean/test/_annotations.coco.json" "$GHOST/ssdd_inj/artefacts.json"; do
    [ -f "$f" ] || { log "缺 $f"; exit 1; }
done
# 补丁自检：train_acm.py 必须已含 --acm_inject_only
"$PY" remote/train_acm.py --help 2>/dev/null | grep -q 'acm_inject_only' \
    || { log "remote/train_acm.py 缺 --acm_inject_only（补丁版未上传？）"; exit 1; }
nvidia-smi >/dev/null 2>&1 || { log "GPU 不可用"; exit 1; }

# ---- 函数 --------------------------------------------------------------------
train_abl_impl() {  # $1=cfg $2=额外训练参数（透传给 train_acm.py）
    local cfg=$1; shift
    local out="$WS/output_abl_${cfg}_s$SEED" logf="$LOG_DIR/abl_${cfg}_s$SEED.log" try rc
    for try in 1 2 3; do
        log "[abl-$cfg] 训练第 $try/3 次启动（续训 last.ckpt），args: $*"
        ( cd "$WS" && PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          "$PY" remote/train_acm.py \
            --dataset_dir "$DATA" --output_dir "$out" --seed "$SEED" --num_workers 12 "$@" ) >> "$logf" 2>&1
        rc=$?
        [ "$rc" -eq 0 ] && { touch "$out/TRAIN_DONE"; log "[abl-$cfg] 训练完成"; return 0; }
        if tail -n 60 "$logf" | grep -qiE 'OutOfMemoryError|CUDA out of memory'; then
            log "[abl-$cfg] OOM，60s 后重试"; sleep 60; continue
        fi
        log "[abl-$cfg] 非 OOM 失败 rc=$rc。查看: $logf"; return "$rc"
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
log "===== ACM 内部消融队列开始（python=$PY, seed=$SEED）====="
fail=0

run_config() {  # $1=cfg $2=是否跑 sup 口径(yes/no) ；其余为训练参数
    local cfg=$1 with_sup=$2; shift 2
    local out="$WS/output_abl_${cfg}_s$SEED"
    local ckpt="$out/checkpoint_best_total.pth"

    if [ -f "$out/TRAIN_DONE" ]; then
        log "[abl-$cfg] TRAIN_DONE 已存在，跳过训练"
    else
        train_abl_impl "$cfg" "$@" || { log "[abl-$cfg] 训练失败，跳过该配置评估"; fail=1; return; }
    fi
    [ -f "$ckpt" ] || { log "[abl-$cfg] 缺 ckpt $ckpt"; fail=1; return; }

    # 3 组 eval：主 test + 注入/干净
    eval_impl abl_${cfg}_main       "$ckpt" "$DATA"                 "test" || fail=1
    eval_impl abl_${cfg}_ssdd_inj   "$ckpt" "$GHOST/rf_ssdd_inj"   "test" || fail=1
    eval_impl abl_${cfg}_ssdd_clean "$ckpt" "$GHOST/rf_ssdd_clean" "test" || fail=1

    local inj_nosup="$EV/abl_${cfg}_ssdd_inj/coco_results_test_nosuppress.json"
    local cln_nosup="$EV/abl_${cfg}_ssdd_clean/coco_results_test_nosuppress.json"
    local inj_sup="$EV/abl_${cfg}_ssdd_inj/coco_results_test.json"
    local cln_sup="$EV/abl_${cfg}_ssdd_clean/coco_results_test.json"

    # nosup 口径（训练侧效应，全部配置）
    attr_impl attr_abl_${cfg}_nosup "$inj_nosup" "$cln_nosup" "$GHOST/ssdd_inj" || fail=1
    fppi_impl abl_${cfg}_inj_nosup   "$GHOST/ssdd_inj"   "$inj_nosup" || fail=1
    fppi_impl abl_${cfg}_clean_nosup "$GHOST/ssdd_clean" "$cln_nosup" || fail=1

    # sup 口径（仅 PV 头受监督的配置）
    if [ "$with_sup" = "yes" ]; then
        attr_impl attr_abl_${cfg}_sup "$inj_sup" "$cln_sup" "$GHOST/ssdd_inj" || fail=1
        fppi_impl abl_${cfg}_inj_sup   "$GHOST/ssdd_inj"   "$inj_sup" || fail=1
        fppi_impl abl_${cfg}_clean_sup "$GHOST/ssdd_clean" "$cln_sup" || fail=1
    fi
}

run_config injonly no  --acm_inject_only
run_config nopv    no  --acm_pv_weight 0
run_config lam05   yes --acm_lam_art 0.5
run_config lam20   yes --acm_lam_art 2.0

# 汇总（含 base/acm s13 参照行）
log "[summary] 生成 ablation_summary.md"
( cd "$WS" && "$PY" remote/ablation_summary.py --ws "$WS" --data "$DATA" \
    --out "$WS/ablation_summary.md" ) >> "$QLOG" 2>&1 || { log "[summary] 失败"; fail=1; }

log "===== ACM 内部消融队列结束（fail=$fail）====="
if [ "$fail" -eq 0 ]; then
    touch "$WS/ABL_DONE"
    log "全部完成（ABL_DONE 已置位）。看 $WS/ablation_summary.md"
else
    log "有失败项，未置 ABL_DONE。查看各步日志: $LOG_DIR/"
fi
exit "$fail"
