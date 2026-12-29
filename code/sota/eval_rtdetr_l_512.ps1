$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
& $py -u sota\eval_sota.py --weights runs\sota\rtdetr_l_s13_512\weights\best.pt --name rtdetr_l_s13_512 --imgsz 512 *> runs\sota\rtdetr_l_512_eval.log
Write-Output "EVAL_RC=$LASTEXITCODE"
