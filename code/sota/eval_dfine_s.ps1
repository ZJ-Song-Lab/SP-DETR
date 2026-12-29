$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$repo = Join-Path $code 'sota\dfine_repo'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $repo
$ckpt = Join-Path $code 'runs\sota\dfine_s_s13\best_stg1.pth'
if (-not (Test-Path $ckpt)) { $ckpt = Join-Path $code 'runs\sota\dfine_s_s13\last.pth' }
& $py -u sota\eval_dfine_sota.py --config sota\dfine_repo\configs\dfine\ssdd\dfine_hgnetv2_s_ssdd.yml --checkpoint $ckpt --name dfine_s_s13 --imgsz 640 *> runs\sota\dfine_s_eval.log
Write-Output "EVAL_RC=$LASTEXITCODE"
