#Requires -Version 5.1
<#
.SYNOPSIS
  从 HuggingFace 的 G1 retargeted 数据集批量下载动作并转成 SuperMimic 的 npz。

.DESCRIPTION
  所有可配置项都在下面的 param() 里。

  组 1  数据来源
    -Dataset        HuggingFace 数据集 id
    -Clips          要下载的片段名（相对该数据集的路径，不带 .pkl）

  组 2  输出
    -OutDir         转换后 npz 的落地目录
    -OutputFps      输出帧率（mjlab 的 csv_to_npz 默认 50）

  组 3  环境路径
    -PythonExe      解释器；留空 = <项目>\.venv\Scripts\python.exe
    -Converter      转换脚本；留空 = <项目>\convert_hf_motion.py

  组 4  模式开关
    -KeepPkl        保留下载的 .pkl 中间文件
    -DryRun         只打印将要做什么

.EXAMPLE
  .\fetch_hf_motions.ps1
  下载默认的走路/跑步片段并转换。

.EXAMPLE
  .\fetch_hf_motions.ps1 -Clips 'lafan1_retargeted/walk2_subject1','lafan1_retargeted/run2_subject1'
#>
[CmdletBinding()]
param(
    # ═══════════════════════════════════════════════════════════════
    #  组 1  数据来源
    # ═══════════════════════════════════════════════════════════════
    [string]$Dataset = 'openhe/g1-retargeted-motions',

    # 片段路径（不含 .pkl）。默认是 Lafan1 的走路与跑步。
    [string[]]$Clips = @(
        'lafan1_retargeted/walk1_subject5',
        'lafan1_retargeted/walk2_subject1',
        'lafan1_retargeted/walk3_subject1',
        'lafan1_retargeted/run1_subject5',
        'lafan1_retargeted/run2_subject1'
    ),

    # ═══════════════════════════════════════════════════════════════
    #  组 2  输出
    # ═══════════════════════════════════════════════════════════════
    [string]$OutDir = '',

    [double]$OutputFps = 50.0,

    # ═══════════════════════════════════════════════════════════════
    #  组 3  环境路径
    # ═══════════════════════════════════════════════════════════════
    [string]$PythonExe = '',

    [string]$Converter = '',

    # ═══════════════════════════════════════════════════════════════
    #  组 4  模式开关
    # ═══════════════════════════════════════════════════════════════
    [switch]$KeepPkl,

    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $root 'assets\motions'
}
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $PythonExe = Join-Path $root '.venv\Scripts\python.exe'
}
if ([string]::IsNullOrWhiteSpace($Converter)) {
    $Converter = Join-Path $root 'convert_hf_motion.py'
}

$cacheDir = Join-Path $env:TEMP 'supermimic_hf_motions'

Write-Host "[INFO] python    : $PythonExe" -ForegroundColor DarkGray
Write-Host "[INFO] converter : $Converter" -ForegroundColor DarkGray
Write-Host "[INFO] out dir   : $OutDir" -ForegroundColor DarkGray
Write-Host "[INFO] clips     : $($Clips.Count)" -ForegroundColor DarkGray

if (-not (Test-Path $PythonExe)) { throw "找不到解释器：$PythonExe" }
if (-not (Test-Path $Converter)) { throw "找不到转换脚本：$Converter" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null

$urlBase = "https://huggingface.co/datasets/$Dataset/resolve/main"

foreach ($clip in $Clips) {
    $leaf = Split-Path $clip -Leaf
    $pkl = Join-Path $cacheDir "$leaf.pkl"
    $npz = Join-Path $OutDir "$leaf.npz"
    $url = "$urlBase/$clip.pkl"

    Write-Host ''
    Write-Host "=== $leaf ===" -ForegroundColor Cyan

    if (Test-Path $npz) {
        Write-Host "  [跳过] 已存在：$npz" -ForegroundColor Yellow
        continue
    }

    if ($DryRun) {
        Write-Host "  [DryRun] 下载 $url" -ForegroundColor DarkGray
        Write-Host "  [DryRun] 转换 -> $npz" -ForegroundColor DarkGray
        continue
    }

    if (-not (Test-Path $pkl)) {
        Write-Host "  下载中..." -ForegroundColor DarkGray
        $code = & curl.exe -s -L --max-time 300 -o $pkl -w "%{http_code}" $url
        if ($code -ne '200') {
            Write-Host "  [失败] HTTP $code : $url" -ForegroundColor Red
            continue
        }
        $mb = [math]::Round((Get-Item $pkl).Length / 1MB, 1)
        Write-Host "  完成 $mb MB" -ForegroundColor DarkGray
    }

    Write-Host "  转换中..." -ForegroundColor DarkGray
    & $PythonExe $Converter $pkl $npz
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [失败] 转换返回 $LASTEXITCODE" -ForegroundColor Red
        continue
    }

    if (-not $KeepPkl) { Remove-Item $pkl -ErrorAction SilentlyContinue }
}

Write-Host ''
Write-Host "=== 结果 ===" -ForegroundColor Cyan
Get-ChildItem $OutDir -Filter '*.npz' |
    Sort-Object Name |
    ForEach-Object {
        $size = [math]::Round($_.Length / 1MB, 1)
        Write-Host ("  {0,-34} {1,6} MB" -f $_.Name, $size)
    }

exit 0
