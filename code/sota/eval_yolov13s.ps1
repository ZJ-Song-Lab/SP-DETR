$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$repo = Join-Path $code 'sota\yolov13_repo'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $repo
& $py -u sota\eval_sota.py --weights runs\sota\yolov13s_s13\weights\best.pt --name yolov13s_s13 --imgsz 640 *> runs\sota\yolov13s_eval.log
Write-Output "EVAL_RC=$LASTEXITCODE"
