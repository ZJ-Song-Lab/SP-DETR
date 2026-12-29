Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ForEach-Object {
    $cl = $_.CommandLine
    if ($cl -match 'run_baseline|train\.py|spawn_main|resume_yolov') {
        Write-Output ("PID={0} MEM={1} CMD={2}" -f $_.ProcessId, [int]($_.WorkingSetSize/1MB), $cl)
    }
}
