$ErrorActionPreference = 'Continue'
$code = 'C:\Users\<server-user>\Documents\code'
$zip = Join-Path $code 'sota\dfine_repo.zip'
$tmp = Join-Path $code 'sota\dfine_unzip'
$dst = Join-Path $code 'sota\dfine_repo'
if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
New-Item -ItemType Directory -Force $tmp | Out-Null
Expand-Archive -Path $zip -DestinationPath $tmp -Force
Move-Item (Join-Path $tmp 'D-FINE-master') $dst
Remove-Item -Recurse -Force $tmp
Write-Output "DFINE_READY"
Get-ChildItem $dst | Select-Object -ExpandProperty Name
