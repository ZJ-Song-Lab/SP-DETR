$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$repo = Join-Path $code 'sota\yolov13_repo'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $repo
& $py -u sota\run_baseline.py --weights weights\sota\yolov13s.pt --name yolov13s_s13 --epochs 100 --patience 25 --imgsz 640 --batch 8 --workers 4 --seed 13 --cache true *> runs\sota\yolov13s_train.log
Write-Output "DONE rc=$LASTEXITCODE"
