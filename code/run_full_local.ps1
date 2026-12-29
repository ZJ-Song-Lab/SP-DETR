# 本机全量补齐队列（RTX 3050 4GB）：
#   组1 lam05: --acm_lam_art 0.5  （表 3-扩展 λ 敏感性，seed 13）
#   组2 lam20: --acm_lam_art 2.0  （表 3-扩展 λ 敏感性，seed 13）
#   组3 acm s23: 完整 ACM，seed 23（表 1a 多种子均值±std）
#   组4 acm s7 : 完整 ACM，seed 7 （表 1a 多种子均值±std）
# 每组: 训练 -> 3 组 eval（main test / rf_inj / rf_clean）-> 归因 -> FPPI。
# 口径: nosup 全部 4 组；lam05/lam20/acm 种子的 PV 头已受监督，另加 sup 口径。
# 配方对齐 run_ablation_local.ps1：有效批 16（2x8）、epochs 100、早停 patience 25、多尺度开。
# 全部幂等：TRAIN_DONE / DONE / json 存在即跳过；训练 OOM 或崩溃可整脚本重跑续训。
# 预计: 每组 ~5.5h + 评测 ~10min，4 组共 ~22h。

$root = 'D:\3-dinghuibianyuan\code'
$py   = 'C:\Users\<local-user>\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location $root
$env:PYTHONUNBUFFERED = '1'

$DATA  = "$root\dataset_ssdd"
$GHOST = "$root\runs\ghost_evalset"
$EV    = "$root\runs\eval_acm"
$FPPI  = "$root\runs\fppi_acm"
$CACHE = "$root\runs\fppi\land_cache_v2.json"

function Log($m) { Write-Output ("[full {0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }

function Train-Impl($out, $seed, $logname, [string[]]$extra) {
    if (Test-Path "$out\TRAIN_DONE") { Log "train:$logname 已完成，跳过"; return $true }
    Log "train:$logname 开始（seed=$seed args=$($extra -join ' ')）"
    & $py "$root\remote\train_acm.py" `
        --dataset_dir $DATA --output_dir $out --batch_size 2 --grad_accum_steps 8 `
        --num_workers 4 --seed $seed @extra `
        *>> "$root\runs\$logname.log"
    if ($LASTEXITCODE -eq 0 -and (Test-Path "$out\checkpoint_best_total.pth")) {
        New-Item -ItemType File -Force -Path "$out\TRAIN_DONE" | Out-Null
        # 训练完成后清掉周期快照（保留 best_total/best_ema/last），磁盘只有 8GB
        Remove-Item "$out\checkpoint_*.ckpt" -Force -ErrorAction SilentlyContinue
        Log "train:$logname 完成"; return $true
    }
    Log "train:$logname 失败 rc=$LASTEXITCODE（见 runs\$logname.log）"; return $false
}

function Eval-Impl($name, $ckpt, $ds) {
    $out = "$EV\$name"
    if (Test-Path "$out\DONE") { Log "eval:$name 已完成，跳过"; return $true }
    Log "eval:$name 开始"
    & $py "$root\remote\eval_acm.py" --dataset_dir $ds --output_dir $out --ckpt $ckpt `
        --variant nano --resolution 512 --batch_size 4 --num_workers 4 --splits test `
        *>> "$root\runs\eval_$name.log"
    if ($LASTEXITCODE -eq 0 -and (Test-Path "$out\coco_results_test_nosuppress.json")) {
        New-Item -ItemType File -Force -Path "$out\DONE" | Out-Null
        Log "eval:$name 完成"; return $true
    }
    Log "eval:$name 失败 rc=$LASTEXITCODE（见 runs\eval_$name.log）"; return $false
}

function Attr-Impl($name, $dtInj, $dtClean) {
    $out = "$EV\$name.json"
    if (Test-Path $out) { Log "attr:$name 已存在，跳过"; return $true }
    Log "attr:$name 开始"
    & $py "$root\tools\ghost_attribution.py" `
        --gt "$GHOST\ssdd_inj\_annotations.coco.json" --dt $dtInj --dt_clean $dtClean `
        --arts "$GHOST\ssdd_inj\artefacts.json" --out $out --conf 0.3 `
        *>> "$root\runs\attr_$name.log"
    if ($LASTEXITCODE -eq 0 -and (Test-Path $out)) { Log "attr:$name 完成"; return $true }
    Log "attr:$name 失败 rc=$LASTEXITCODE"; return $false
}

function Fppi-Impl($name, $g, $dt) {
    $out = "$FPPI\$name"
    if (Test-Path "$out\summary.json") { Log "fppi:$name 已存在，跳过"; return $true }
    Log "fppi:$name 开始"
    & $py "$root\tools\fppi_eval.py" `
        --gt "$g\_annotations.coco.json" --dt $dt --img_dir $g `
        --out $out --conf 0.3 --cache $CACHE `
        *>> "$root\runs\fppi_$name.log"
    if ($LASTEXITCODE -eq 0 -and (Test-Path "$out\summary.json")) { Log "fppi:$name 完成"; return $true }
    Log "fppi:$name 失败 rc=$LASTEXITCODE"; return $false
}

# ---- 一组完整流程：训练 + 3 eval + 归因/FPPI 双口径 ----
# $tag      评测目录名前缀（abl_lam05 / acm_main_s23 ...）
# $trainOut 训练输出目录; $seed 种子; $extra 训练额外参数
function Run-Cfg($tag, $trainOut, $seed, $logname, [string[]]$extra, $withSup) {
    Log "===== 配置 $tag 开始 ====="
    $ok = Train-Impl $trainOut $seed $logname $extra
    if (-not $ok) { Log "===== 配置 $tag 结束（训练失败）====="; return }
    $ckpt = "$trainOut\checkpoint_best_total.pth"
    $ok = $true
    $ok = ($ok -and (Eval-Impl "${tag}_main"       $ckpt $DATA))
    $ok = ($ok -and (Eval-Impl "${tag}_ssdd_inj"   $ckpt "$GHOST\rf_inj"))
    $ok = ($ok -and (Eval-Impl "${tag}_ssdd_clean" $ckpt "$GHOST\rf_clean"))
    $injNosup = "$EV\${tag}_ssdd_inj\coco_results_test_nosuppress.json"
    $clnNosup = "$EV\${tag}_ssdd_clean\coco_results_test_nosuppress.json"
    $injSup   = "$EV\${tag}_ssdd_inj\coco_results_test.json"
    $clnSup   = "$EV\${tag}_ssdd_clean\coco_results_test.json"
    $ok = ($ok -and (Attr-Impl "attr_${tag}_nosup" $injNosup $clnNosup))
    $ok = ($ok -and (Fppi-Impl "${tag}_inj_nosup"   "$GHOST\ssdd_inj"   $injNosup))
    $ok = ($ok -and (Fppi-Impl "${tag}_clean_nosup" "$GHOST\ssdd_clean" $clnNosup))
    if ($withSup) {
        $ok = ($ok -and (Attr-Impl "attr_${tag}_sup" $injSup $clnSup))
        $ok = ($ok -and (Fppi-Impl "${tag}_inj_sup"   "$GHOST\ssdd_inj"   $injSup))
        $ok = ($ok -and (Fppi-Impl "${tag}_clean_sup" "$GHOST\ssdd_clean" $clnSup))
    }
    Log "===== 配置 $tag 结束（ok=$ok）====="
}

Run-Cfg 'abl_lam05' "$root\runs\abl_lam05_local_s13" 13 'abl_lam05_local_s13' @('--acm_lam_art','0.5') $true
Run-Cfg 'abl_lam20' "$root\runs\abl_lam20_local_s13" 13 'abl_lam20_local_s13' @('--acm_lam_art','2.0') $true
Run-Cfg 'acm_s23'   "$root\runs\acm_nano_local_s23" 23 'acm_nano_local_s23'  @() $true
Run-Cfg 'acm_s7'    "$root\runs\acm_nano_local_s7"   7 'acm_nano_local_s7'   @() $true

Log "全部本机补齐队列结束"
