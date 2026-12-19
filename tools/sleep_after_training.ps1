$root = 'D:\work\zhiyu'
$log = Join-Path $root 'models\sleep.log'
function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Out-File -FilePath $log -Append -Encoding utf8 }

Log '睡眠看门狗启动，等待训练进程 1260 退出'
while (Get-Process -Id 1260 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
Log '训练进程已退出'

$last = Select-String -Path (Join-Path $root 'models\train_final.err') -Pattern 'step (\d+)/8000' | Select-Object -Last 1
if (-not $last -or $last.Line -notmatch 'step 8000/8000') {
    Log "最后进度不是 8000/8000，放弃睡眠：$($last.Line)"
    exit
}
Log '已确认 8000/8000，等待评测'

$deadline = (Get-Date).AddMinutes(25)
while ((Get-Date) -lt $deadline) {
    $eval = Get-Process hnal-1 -ErrorAction SilentlyContinue
    if (-not $eval -and (Test-Path (Join-Path $root 'models\eval_after_train.txt'))) { break }
    Start-Sleep -Seconds 30
}

Log '评测结束或等待超时，执行睡眠'
rundll32.exe powrprof.dll,SetSuspendState 0,1,0
Log '睡眠命令已返回'