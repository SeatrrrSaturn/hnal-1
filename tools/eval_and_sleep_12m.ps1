param(
    [int]$TrainPid = 0,
    [int]$TotalSteps = 10000,
    [string]$Model = 'models\base_12m.bin'
)
$root = 'D:\work\zhiyu'
$log = Join-Path $root 'models\sleep.log'
$err = Join-Path $root 'models\train_12m.err'
$exe = Join-Path $root 'build\hnal-1.exe'
$evalOut = Join-Path $root 'models\eval_12m.txt'
function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Out-File -FilePath $log -Append -Encoding utf8 }

Log "12M 看门狗启动，等待训练进程 $TrainPid 退出（目标 $TotalSteps 步）"
while (Get-Process -Id $TrainPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
Log '12M 训练进程已退出'

$last = Select-String -Path $err -Pattern 'step (\d+)/' | Select-Object -Last 1
if (-not $last -or $last.Line -notmatch "step $TotalSteps/$TotalSteps") {
    Log "最后进度不是 $TotalSteps/$TotalSteps，放弃评测：$($last.Line)"
    exit
}
Log "已确认 $TotalSteps/$TotalSteps，把 $Model 复制为 models\base.bin"
Copy-Item (Join-Path $root $Model) (Join-Path $root 'models\base.bin') -Force

$qs = @(
    '用一句话介绍你自己。',
    '采访一个人时，怎么让他愿意说真话？',
    '你怎么看写作这件事？',
    '你最近在读什么书？',
    '你小时候是什么样的？',
    '可以讲讲你的童年吗？',
    '你为什么想写作？',
    '你觉得自己是谁？'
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
    $psi.WorkingDirectory = $root
    $pr = [Diagnostics.Process]::Start($psi)
    $a = $pr.StandardOutput.ReadToEnd()
    $null = $pr.StandardError.ReadToEnd()
    $pr.WaitForExit()
    $out.Add("问：$q")
    $out.Add($a.Trim())
    $out.Add('')
}
[IO.File]::WriteAllText($evalOut, ($out -join "`n"), [Text.UTF8Encoding]::new($false))
Log '12M 评测已写入 eval_12m.txt（不执行睡眠）'