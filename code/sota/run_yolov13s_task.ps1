$ErrorActionPreference = 'Stop'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$sota = Join-Path $code 'runs\sota'
$repo = Join-Path $code 'sota\yolov13_repo'
New-Item -ItemType Directory -Force -Path $sota | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $repo
$args = @(
    '-u', 'sota\run_baseline.py',
    '--weights', 'weights\sota\yolov13s.pt',
    '--name', 'yolov13s_s13',
    '--epochs', '100',
    '--patience', '25',
    '--imgsz', '640',
    '--batch', '8',
    '--workers', '4',
    '--seed', '13',
    '--cache', 'true'
)
$p = Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $code `
    -RedirectStandardOutput (Join-Path $sota 'yolov13s_train.log') `
    -RedirectStandardError (Join-Path $sota 'yolov13s_train.err') `
    -WindowStyle Hidden -PassThru
Write-Output "PID=$($p.Id) STARTED"
