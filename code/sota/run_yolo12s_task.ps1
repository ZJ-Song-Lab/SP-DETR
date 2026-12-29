$ErrorActionPreference = 'Stop'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$sota = Join-Path $code 'runs\sota'
New-Item -ItemType Directory -Force -Path $sota | Out-Null
$env:PYTHONIOENCODING = 'utf-8'
$args = @(
    '-u', 'sota\run_baseline.py',
    '--weights', 'weights\sota\yolo12s.pt',
    '--name', 'yolo12s_s13',
    '--epochs', '100',
    '--patience', '25',
    '--imgsz', '640',
    '--batch', '8',
    '--workers', '4',
    '--seed', '13',
    '--cache', 'true'
)
$p = Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $code `
    -RedirectStandardOutput (Join-Path $sota 'yolo12s_train.log') `
    -RedirectStandardError (Join-Path $sota 'yolo12s_train.err') `
    -WindowStyle Hidden -PassThru
Write-Output "PID=$($p.Id) STARTED"
