$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
& $py -u sota\eval_sota.py --weights runs\sota\yolo12s_s13\weights\best.pt --name yolo12s_s13 --imgsz 640
Write-Output "EVAL_RC=$LASTEXITCODE"
