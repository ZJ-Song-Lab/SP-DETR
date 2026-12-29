$ErrorActionPreference = 'Stop'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
& $py -u sota\run_baseline.py --weights weights\sota\yolo12s.pt --name yolo12s_s13 --epochs 100 --patience 25 --imgsz 640 --batch 8 --workers 4 --seed 13 --cache true *> runs\sota\yolo12s_train.log
Write-Output "DONE rc=$LASTEXITCODE"
