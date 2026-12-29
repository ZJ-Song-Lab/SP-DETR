$ErrorActionPreference = 'Stop'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = (Join-Path $code 'sota\yolov13_repo')
& $py -c "import sys, ultralytics; print('PY', sys.executable); print('UL', ultralytics.__version__, ultralytics.__file__); from ultralytics import YOLO; m=YOLO(r'weights\sota\yolov13s.pt'); print('PARAMS', sum(p.numel() for p in m.model.parameters())/1e6)"
Write-Output "RC=$LASTEXITCODE"
