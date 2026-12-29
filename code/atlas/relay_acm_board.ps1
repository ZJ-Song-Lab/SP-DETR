# 接力脚本：等本机全量训练队列（run_full_local.ps1）结束后，自动完成
#   ACM ONNX 导出 -> 上板 ATC -> 板上全 test 集推理 -> 拉回结果。
# 队列退出即触发（无论成败；导出失败不影响队列产物）。
# 注意：必须以 run_in_background 方式运行（子进程依赖宿主 shell 存活）。
# 日志: runs\atlas_acm\relay.log

$root = 'D:\3-dinghuibianyuan\code'
$py   = 'C:\Users\<local-user>\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location $root
$log = "$root\runs\atlas_acm\relay.log"
New-Item -ItemType Directory -Force -Path "$root\runs\atlas_acm" | Out-Null

function L($m) { "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" | Tee-Object -FilePath $log -Append }

# ---- 阶段0：等待训练队列进程退出（PID 24668 或命令行匹配）----
L "接力启动，等待训练队列（run_full_local.ps1）退出..."
$seen = $false
while ($true) {
    $q = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
         Where-Object { $_.CommandLine -like '*run_full_local.ps1*' }
    if ($q) { $seen = $true; Start-Sleep -Seconds 120; continue }
    if ($seen) { L "训练队列进程已退出"; break }
    # 队列进程不存在（可能尚未启动或早已结束）——若 lam05 评测已完成也视为结束
    if (Test-Path "$root\runs\eval_acm\abl_lam05_main\DONE") { L "未监测到队列进程但 lam05 评测已完成，直接接力"; break }
    Start-Sleep -Seconds 300
}
Start-Sleep -Seconds 60   # 等文件句柄/显存释放

# ---- 阶段0b：补跑队列一次（幂等：已完成组跳过；lam05 从 last.ckpt 续训）----
L "阶段0b：重跑 run_full_local.ps1 补完失败/未完成组（幂等）"
& powershell -NoProfile -ExecutionPolicy Bypass -File "$root\run_full_local.ps1" *>> $log
L "补跑队列退出（exit=$LASTEXITCODE）"
Start-Sleep -Seconds 60

# ---- 阶段1：ONNX 导出（队列结束后全速，无 OMP 限制）----
L "阶段1：导出 ACM ONNX（512, opset17）"
& $py -u "$root\atlas\export_acm_onnx.py" *>> $log
if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$root\runs\atlas_acm\onnx\rfdetr_nano_ssdd512_acm.onnx")) {
    L "导出失败（exit=$LASTEXITCODE），接力中止"; exit 1
}
L "ONNX 导出成功"

# ---- 阶段2：上板（上传 -> ATC 排队转换 -> 全集推理 -> 拉回）----
L "阶段2：板上流程（上传/ATC/推理/拉回）"
& $py -u "$root\atlas\run_acm_board.py" --stage all *>> $log
if ($LASTEXITCODE -ne 0) { L "板上流程失败（exit=$LASTEXITCODE）"; exit 1 }
L "板上流程完成"

# ---- 阶段3：本地 COCO 评估 ----
L "阶段3：本地 mAP 评估"
& $py -u "$root\atlas\post_eval.py" --dt "$root\runs\atlas_acm\results_acm_nano\coco_results.json" *>> $log
L "接力全部完成"
