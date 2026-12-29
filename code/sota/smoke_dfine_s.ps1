$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$repo = Join-Path $code 'sota\dfine_repo'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $repo
& $py -u sota\dfine_repo\train.py -c sota\dfine_repo\configs\dfine\ssdd\dfine_hgnetv2_s_ssdd.yml --tuning weights\sota\dfine_s_coco.pth --output-dir runs\sota\dfine_s_smoke --seed 13 --use-amp -d cuda:0 -u epochs=1 *> runs\sota\dfine_s_smoke.log
Write-Output "SMOKE_RC=$LASTEXITCODE"
