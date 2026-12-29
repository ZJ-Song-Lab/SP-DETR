$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$repo = Join-Path $code 'sota\dfine_repo'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $repo
& $py -u sota\eval_dfine_sota.py --config sota\dfine_repo\configs\dfine\ssdd\dfine_hgnetv2_s_ssdd.yml --checkpoint runs\sota\dfine_s_smoke\best_stg1.pth --name dfine_s_smoke --imgsz 640 *> runs\sota\dfine_s_smoke_eval.log
Write-Output "EVAL_RC=$LASTEXITCODE"
