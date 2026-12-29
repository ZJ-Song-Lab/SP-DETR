$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
& $py -u sota\run_baseline.py --weights weights\sota\rtdetr-l.pt --name rtdetr_l_s13_512 --imgsz 512 --epochs 100 --patience 25 --batch 8 --workers 4 --seed 13 --cache true *> runs\sota\rtdetr_l_512_train.log
Write-Output "DONE rc=$LASTEXITCODE"
