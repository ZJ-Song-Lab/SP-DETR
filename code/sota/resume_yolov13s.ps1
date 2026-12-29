$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$py = Join-Path $code '.venv\Scripts\python.exe'
$repo = Join-Path $code 'sota\yolov13_repo'
Set-Location $code
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = $repo
& $py -u sota\resume_yolov13s.py *> runs\sota\yolov13s_resume.log
Write-Output "DONE rc=$LASTEXITCODE"
