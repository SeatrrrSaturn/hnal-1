# 编译 zhiyu（Windows / clang++ 或 g++）
# 用法: pwsh -File build.ps1
param(
    [string]$Compiler = ""
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$outDir = Join-Path $root "build"
New-Item -ItemType Directory -Force $outDir | Out-Null

$clangCandidates = @(
    "C:\Program Files\Windhawk\Compiler\bin\clang++.exe",
    "C:\Program Files\LLVM\bin\clang++.exe"
)

function Find-Compiler {
    if ($Compiler) { return @{ Path = $Compiler; Kind = "clang" } }
    foreach ($c in $clangCandidates) {
        if (Test-Path $c) { return @{ Path = $c; Kind = "clang" } }
    }
    $g = Get-Command g++ -ErrorAction SilentlyContinue
    if ($g) { return @{ Path = $g.Source; Kind = "gcc" } }
    throw "未找到 clang++ / g++，请用 -Compiler 指定编译器路径"
}

$cc = Find-Compiler
$src = Get-ChildItem (Join-Path $root "src\*.cpp") | ForEach-Object { $_.FullName }
$exe = Join-Path $outDir "hnal-1.exe"

if ($cc.Kind -eq "clang") {
    # Windhawk 自带的 clang 交叉工具链，需要显式指定 mingw 目标
    & $cc.Path --target=x86_64-w64-windows-gnu -std=c++20 -O3 -ffast-math -mavx2 -mfma -fopenmp `
        -DNDEBUG -Wall -Wextra -Wno-unused-parameter -Wno-unused-function `
        -I (Join-Path $root "src") @src -o $exe -lwinhttp -static-libgcc -static-libstdc++
    $omp = Join-Path (Split-Path $cc.Path) "..\x86_64-w64-mingw32\bin\libomp.dll"
    if (Test-Path $omp) { Copy-Item $omp $outDir -Force }
} else {
    & $cc.Path -std=c++20 -O3 -ffast-math -mavx2 -mfma -fopenmp -DNDEBUG -Wall -Wextra `
        -Wno-unused-parameter -Wno-unused-function -I (Join-Path $root "src") @src -o $exe -lwinhttp
    if ($LASTEXITCODE -ne 0) { throw "编译失败" }
    $gomp = & $cc.Path -print-file-name=libgomp-1.dll 2>$null
    if ($gomp -and (Test-Path $gomp)) { Copy-Item $gomp $outDir -Force }
}

if ($LASTEXITCODE -ne 0) { throw "编译失败" }
Write-Host "已生成 $exe"
& $exe help | Select-Object -First 1