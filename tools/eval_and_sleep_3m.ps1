$root = 'D:\work\zhiyu'
$log = Join-Path $root 'models\sleep.log'
$err = Join-Path $root 'models\train_3m.err'
$exe = Join-Path $root 'build\hnal-1.exe'
$evalOut = Join-Path $root 'models\eval_3m.txt'
function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Out-File -FilePath $log -Append -Encoding utf8 }

Log '3.75M 看门狗启动，等待训练进程 23396 退出'
while (Get-Process -Id 23396 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
Log '训练进程已退出'

$last = Select-String -Path $err -Pattern 'step (\d+)/8000' | Select-Object -Last 1
if (-not $last -or $last.Line -notmatch 'step 8000/8000') {
    Log "最后进度不是 8000/8000，放弃评测与睡眠：$($last.Line)"
    exit
}
Log '已确认 8000/8000，开始评测'

$qs = @(
    '用一句话介绍你自己。',
    '采访一个人时，怎么让他愿意说真话？',
    '你怎么看写作这件事？',
    '你最近在读什么书？',
    '你小时候是什么样的？',
    '可以讲讲你的童年吗？'
)
$out = [System.Collections.Generic.List[string]]::new()
foreach ($q in $qs) {
    $psi = [Diagnostics.ProcessStartInfo]::new($exe, "ask `"$q`" --no-stream --max-new 96 --threads 4")
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
    $psi.CreateNoWindow = $true
    $pr = [Diagnostics.Process]::Start($psi)
    $a = $pr.StandardOutput.ReadToEnd()
    $null = $pr.StandardError.ReadToEnd()
    $pr.WaitForExit()
    $out.Add("问：$q")
    $out.Add($a.Trim())
    $out.Add('')
}
[IO.File]::WriteAllText($evalOut, ($out -join "`n"), [Text.UTF8Encoding]::new($false))
Log '评测已写入 eval_3m.txt，执行睡眠'
rundll32.exe powrprof.dll,SetSuspendState 0,1,0
Log '睡眠命令已返回'