$ErrorActionPreference = 'Continue'
Set-Location D:\work\zhiyu
while (Get-Process -Id 1260 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 60 }
$exe = 'D:\work\zhiyu\build\hnal-1.exe'
$qs = @(
    '用一句话介绍你自己。',
    '采访一个人时，怎么让他愿意说真话？',
    '你怎么看写作这件事？',
    '你最近在读什么书？'
)
$lines = @()
foreach ($q in $qs) {
    $a = & $exe ask $q --no-stream --max-new 96 --threads 4 2>&1 | Out-String
    $lines += "问：$q"
    $lines += $a.Trim()
    $lines += ''
}
$lines -join "`n" | Set-Content -Path 'D:\work\zhiyu\models\eval_after_train.txt' -Encoding utf8