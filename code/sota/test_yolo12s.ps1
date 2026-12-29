$ErrorActionPreference = 'Stop'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
& $py -u sota\run_baseline.py --weights weights\sota\yolo12s.pt --name probe_yolo12s --epochs 1 --patience 5 --imgsz 640 --batch 8 --workers 2 --seed 13 --cache false
Write-Output "RC=$LASTEXITCODE"
