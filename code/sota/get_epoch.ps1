$log = 'C:\Users\<server-user>\Documents\code\runs\sota\dfine_s_train.log'
$lines = Get-Content $log -Tail 300
$ep = $lines | Where-Object { $_ -match 'Epoch: \[' } | Select-Object -Last 1
if ($ep) { Write-Output $ep }
$best = $lines | Where-Object { $_ -match 'best_stat' } | Select-Object -Last 3
if ($best) { Write-Output ($best -join ' | ') }
