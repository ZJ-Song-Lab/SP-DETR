# 本机消融评测队列：injonly / nopv 两组（训练已完成）
# 每组：eval(main test / rf_inj / rf_clean) -> 归因(nosup) -> FPPI(inj/clean, nosup)
# 目录命名与远程 queue_ablation.sh 对齐，便于复用汇总口径。
$root = 'D:\3-dinghuibianyuan\code'
$py   = 'C:\Users\<local-user>\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location $root
$env:PYTHONUNBUFFERED = '1'

$DATA   = "$root\dataset_ssdd"
$GHOST  = "$root\runs\ghost_evalset"
$EV     = "$root\runs\eval_acm"
$FPPI   = "$root\runs\fppi_acm"
$CACHE  = "$root\runs\fppi\land_cache_v2.json"
New-Item -ItemType Directory -Force -Path $EV, $FPPI | Out-Null

function Log($m) { Write-Output ("[abl-eval {0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m) }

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

function Run-Cfg($cfg) {
    $ckpt = "$root\runs\abl_${cfg}_local_s13\checkpoint_best_total.pth"
    if (-not (Test-Path $ckpt)) { Log "缺 ckpt: $ckpt"; return }
    Log "===== 配置 $cfg 开始 ====="
    $ok = $true
    $ok = ($ok -and (Eval-Impl "abl_${cfg}_main"       $ckpt $DATA))
    $ok = ($ok -and (Eval-Impl "abl_${cfg}_ssdd_inj"   $ckpt "$GHOST\rf_inj"))
    $ok = ($ok -and (Eval-Impl "abl_${cfg}_ssdd_clean" $ckpt "$GHOST\rf_clean"))
    $injNosup = "$EV\abl_${cfg}_ssdd_inj\coco_results_test_nosuppress.json"
    $clnNosup = "$EV\abl_${cfg}_ssdd_clean\coco_results_test_nosuppress.json"
    $ok = ($ok -and (Attr-Impl "attr_abl_${cfg}_nosup" $injNosup $clnNosup))
    $ok = ($ok -and (Fppi-Impl "abl_${cfg}_inj_nosup"   "$GHOST\ssdd_inj"   $injNosup))
    $ok = ($ok -and (Fppi-Impl "abl_${cfg}_clean_nosup" "$GHOST\ssdd_clean" $clnNosup))
    Log "===== 配置 $cfg 结束（ok=$ok）====="
}

Run-Cfg 'injonly'
Run-Cfg 'nopv'
Log "全部本机消融评测结束"
