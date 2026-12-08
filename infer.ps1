<#
.SYNOPSIS
    SuperMimic 推理启动器：加载本地或云端的训练模型，在仿真里 rollout。

.DESCRIPTION
    对 infer.py 的一层薄包装：挑 venv、设 PYTHONPATH、指定 W&B 服务器，
    然后把参数透传给 infer.py。

    ══════════════════════════════════════════════════════════════════
      所有可改参数都在下面 param() 里，按用途分成了 6 组。
      改默认值 = 直接改这里；单次覆盖 = 命令行传参（优先级更高）。
    ══════════════════════════════════════════════════════════════════

    组 1  模型来源
      -Mode               auto | local | cloud
                          auto：路径存在当 local，三段式 entity/project/run_id 当 cloud
      -Model              权重目录，或 entity/project/run_id
                          留空 = 自动取 logs\<Task>\ 下最新的一个 checkpoint

    组 2  任务与动作数据
      -Task               SuperMimic-GenCoord-G1 | SuperMimic-MaxCoord-G1
      -Motion             motion npz 路径或 glob；留空则依次尝试
                          云端 run 关联的 motion → assets/motions/standing_synthetic.npz
      -InitialTask        motion | velocity，viewer 打开时先跑哪一路任务

    组 3  可视化
      -Viewer             viser | native | auto
                          viser = 浏览器 3D 页面，无需显示设备
                          native = mujoco 原生窗口，需要真实显示设备
      -ViserPort          viser 的 HTTP 端口，默认 8080（被占用时改这里）
      -NumStepsRollout    viewer 最多跑多少个 env step，默认 1000000

    组 4  计算设备
      -Device             torch 设备，如 cuda:0 / cuda:1 / cpu
                          留空 = 有 CUDA 就用 cuda:0

    组 5  环境路径（一般不用动）
      -PythonExe          解释器路径；留空 = 自动找 <项目>\.venv\Scripts\python.exe
      -MjlabSrc           mjlab_research\src 路径；留空 = 自动找同级目录
      -WandbBaseUrl       W&B 服务器，默认官方 https://api.wandb.ai
                          如果 ~/.config/wandb/settings 里残留了别的 base_url，
                          这里显式覆盖可以避免云端模式报 AuthenticationError

    组 6  模式开关
      -CheckOnly          只加载权重、打印摘要，不开 viewer（约 20 秒，自检用）
      -RandomWeights      完全不读 checkpoint，网络保持随机初始化
                          只用来验证管道（env/动作维度/viewer）通不通，动作无意义
      -ListRuns           列出云端所有 run 及其 model artifact，然后退出

.EXAMPLE
    .\infer.ps1
    加载 logs 下最新的本地 checkpoint，开 viser。

.EXAMPLE
    .\infer.ps1 -Model xdrshjr-xdu/supermimic/08rlxp2p
    从云端 run 拉 :latest model artifact（之后按 digest 缓存）。

.EXAMPLE
    .\infer.ps1 -CheckOnly
    只验证权重能不能加载，不开浏览器。改完代码先跑这个。

.EXAMPLE
    .\infer.ps1 -ListRuns
    看看哪些 run 真的有可用的 model artifact。

.EXAMPLE
    .\infer.ps1 -ViserPort 8090 -Device cuda:1 -InitialTask velocity
    换端口、换卡、先跑速度任务。
#>
[CmdletBinding()]
param(
    # ═══════════════════════════════════════════════════════════════
    #  组 1  模型来源
    # ═══════════════════════════════════════════════════════════════
    # auto = 嗅探；local = 本地权重目录；cloud = W&B run
    [ValidateSet('auto', 'local', 'cloud')]
    [string]$Mode = 'local',

    # 权重目录，或 entity/project/run_id。留空 = logs\<Task>\ 下最新的一个
    [string]$Model = 'logs/SuperMimic-GenCoord-G1/2026-12-03_07-21-16',

    # ═══════════════════════════════════════════════════════════════
    #  组 2  任务与动作数据
    # ═══════════════════════════════════════════════════════════════
    # 必须和训练时用的 representation 一致（GenCoord 配 gencoord 的 run）
    [string]$Task = 'SuperMimic-GenCoord-G1',

    # 留空 = 云端 motion artifact → 仓库自带的合成站立动作
    [string]$Motion = '',

    [ValidateSet('motion', 'velocity')]
    [string]$InitialTask = 'motion',

    # ═══════════════════════════════════════════════════════════════
    #  组 3  可视化
    # ═══════════════════════════════════════════════════════════════
    # viser = 浏览器页面（无显示设备也能用）；native = mujoco 原生窗口
    [ValidateSet('auto', 'native', 'viser')]
    [string]$Viewer = 'viser',

    # viser 的 HTTP 端口；8080 被占用时改这里
    [int]$ViserPort = 8080,

    # viewer 最多跑多少 step（到上限后 viewer 自己停）
    [int]$NumStepsRollout = 1000000,

    # ═══════════════════════════════════════════════════════════════
    #  组 4  计算设备
    # ═══════════════════════════════════════════════════════════════
    # 留空 = 有 CUDA 就用 cuda:0
    [string]$Device = '',

    # ═══════════════════════════════════════════════════════════════
    #  组 5  环境路径（一般不用动）
    # ═══════════════════════════════════════════════════════════════
    # 留空 = 自动找 <项目>\.venv\Scripts\python.exe
    [string]$PythonExe = '',

    # 留空 = 自动找 <项目同级>\mjlab_research\src
    [string]$MjlabSrc = '',

    # W&B 服务器；显式覆盖可绕开残留的全局 settings 里的错误 base_url
    [string]$WandbBaseUrl = 'https://api.wandb.ai',

    # ═══════════════════════════════════════════════════════════════
    #  组 6  模式开关
    # ═══════════════════════════════════════════════════════════════
    # 只加载权重看看，不开 viewer
    [switch]$CheckOnly,

    # 不加载任何权重：网络保持随机初始化，只用来验证管道通不通
    [switch]$RandomWeights,

    # 列出云端 run 及其 model artifact 后退出
    [switch]$ListRuns
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# ---------------------------------------------------------------------------
# 下面一般不需要改
# ---------------------------------------------------------------------------

function Get-PythonExe {
    param([string]$Requested)

    if (-not [string]::IsNullOrWhiteSpace($Requested)) {
        if (-not (Test-Path $Requested)) { throw "PythonExe not found: $Requested" }
        return (Resolve-Path $Requested).Path
    }

    $candidates = @(
        (Join-Path $root '.venv\Scripts\python.exe'),
        (Join-Path $root '..\..\.venv\Scripts\python.exe')
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) { return (Resolve-Path $candidate).Path }
    }
    throw "No venv python found. Expected $root\.venv\Scripts\python.exe"
}

function Get-MjlabSrc {
    param([string]$Requested)

    if (-not [string]::IsNullOrWhiteSpace($Requested)) {
        if (-not (Test-Path $Requested)) { throw "MjlabSrc not found: $Requested" }
        return (Resolve-Path $Requested).Path
    }

    $sibling = Join-Path (Split-Path $root -Parent) 'mjlab_research\src'
    if (Test-Path $sibling) { return (Resolve-Path $sibling).Path }
    return $null
}

function Get-NewestLocalModel {
    param([string]$TaskId)

    $taskDir = Join-Path $root "logs\$TaskId"
    if (-not (Test-Path $taskDir)) {
        throw "No local checkpoints under $taskDir - train first, or pass -Model."
    }
    $newest = Get-ChildItem $taskDir -Directory |
        Where-Object { Test-Path (Join-Path $_.FullName 'actor.pt') } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $newest) {
        throw "No folder with actor.pt under $taskDir - train first, or pass -Model."
    }
    Write-Host "[INFO] Newest local checkpoint: $($newest.FullName)" -ForegroundColor Cyan
    return $newest.FullName
}

# --- environment -----------------------------------------------------------
$python = Get-PythonExe -Requested $PythonExe
$env:PYTHONPATH = (Join-Path $root 'src')
$mjlab = Get-MjlabSrc -Requested $MjlabSrc
if ($mjlab) {
    $env:PYTHONPATH = "$($env:PYTHONPATH);$mjlab"
} else {
    Write-Host "[WARN] mjlab_research sibling not found; relying on the installed package." -ForegroundColor Yellow
}

$env:WANDB_BASE_URL = $WandbBaseUrl
$env:_VISER_PORT_OVERRIDE = "$ViserPort"

# --- resolve the model -----------------------------------------------------
if ($RandomWeights) {
    # No checkpoint: infer.py ignores -Model and uses default runner cfg.
    $Model = ''
    $Mode = 'auto'
}
elseif (-not $ListRuns -and [string]::IsNullOrWhiteSpace($Model)) {
    if ($Mode -eq 'cloud') {
        throw "-Mode cloud needs an explicit -Model entity/project/run_id."
    }
    $Model = Get-NewestLocalModel -TaskId $Task
    $Mode = 'local'
}
elseif (-not [string]::IsNullOrWhiteSpace($Model) -and $Mode -eq 'auto') {
    if (Test-Path $Model) {
        $Model = (Resolve-Path $Model).Path
        $Mode = 'local'
    } else {
        $Mode = 'cloud'
    }
}

# --- assemble the call -----------------------------------------------------
$pyArgs = @((Join-Path $root 'infer.py'), '--task', $Task, '--viewer', $Viewer,
    '--num-steps-rollout', $NumStepsRollout, '--initial-task', $InitialTask)

if (-not $ListRuns -and $Model) {
    $pyArgs += @('--model', $Model, '--source', $Mode)
}
if ($RandomWeights) { $pyArgs += '--random-weights' }
if (-not [string]::IsNullOrWhiteSpace($Motion)) {
    $pyArgs += @('--motion-file', $Motion)
}
if (-not [string]::IsNullOrWhiteSpace($Device)) {
    $pyArgs += @('--device', $Device)
}
if ($CheckOnly) { $pyArgs += '--check-only' }
if ($ListRuns) { $pyArgs += '--list-runs' }

Write-Host "[INFO] python   : $python" -ForegroundColor DarkGray
Write-Host "[INFO] mode     : $Mode" -ForegroundColor DarkGray
if ($RandomWeights) {
    Write-Host '[INFO] model    : <none: random weights>' -ForegroundColor DarkGray
} else {
    Write-Host "[INFO] model    : $Model" -ForegroundColor DarkGray
}
Write-Host "[INFO] task     : $Task" -ForegroundColor DarkGray
Write-Host "[INFO] viewer   : $Viewer (port $ViserPort)" -ForegroundColor DarkGray
if (-not [string]::IsNullOrWhiteSpace($Device)) {
    Write-Host "[INFO] device   : $Device" -ForegroundColor DarkGray
}
if ($CheckOnly) {
    Write-Host '[INFO] check-only: weights load, viewer skipped' -ForegroundColor DarkGray
}

# --- run -------------------------------------------------------------------
& $python @pyArgs
exit $LASTEXITCODE
