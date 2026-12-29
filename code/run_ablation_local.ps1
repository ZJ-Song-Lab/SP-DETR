# 本机 ACM 消融双组串行训练（RTX 3050 4GB）
#   组1 injonly: 注入照常、伪影标签置空（无联合辅助列，伪影当背景负样本；pv_weight 自动 0）
#   组2 nopv:    注入+联合匹配齐全，但 --acm_pv_weight 0（无 PV 头监督）
# 配方对齐远程 M1：有效批 16（2x8）、lr 1e-4、epochs 100、早停 patience 25、seed 13、多尺度开
# 断点自动续训（output_dir 下有 last.ckpt 时自动 resume）。
# 日志: runs\abl_{cfg}_local_s13.log

$root = 'D:\3-dinghuibianyuan\code'
$py   = 'C:\Users\<local-user>\AppData\Local\Programs\Python\Python312\python.exe'
Set-Location $root
$env:PYTHONUNBUFFERED = '1'

$common = @(
    '--dataset_dir', "$root\dataset_ssdd",
    '--batch_size', '2', '--grad_accum_steps', '8',
    '--num_workers', '4', '--seed', '13'
)

Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === 组1/2 injonly 开始 ==="
& $py (Join-Path $root 'remote\train_acm.py') @common `
    --output_dir "$root\runs\abl_injonly_local_s13" `
    --acm_inject_only *>> "$root\runs\abl_injonly_local_s13.log"
Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === 组1 injonly 退出码 $LASTEXITCODE ==="

Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === 组2/2 nopv 开始 ==="
& $py (Join-Path $root 'remote\train_acm.py') @common `
    --output_dir "$root\runs\abl_nopv_local_s13" `
    --acm_pv_weight 0 *>> "$root\runs\abl_nopv_local_s13.log"
Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === 组2 nopv 退出码 $LASTEXITCODE ==="

Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === 全部完成 ==="
