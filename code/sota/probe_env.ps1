$ErrorActionPreference = 'Stop'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
Write-Output "PY_EXISTS=$(Test-Path $py)"
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
& $py -c "import sys, ultralytics; print('PY', sys.executable); print('UL', ultralytics.__version__); from ultralytics import YOLO; m=YOLO(r'weights\sota\yolo12s.pt'); print('PARAMS', sum(p.numel() for p in m.model.parameters())/1e6)"
Write-Output "RC=$LASTEXITCODE"
