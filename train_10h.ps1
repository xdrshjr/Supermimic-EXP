#Requires -Version 5.1
<#
.SYNOPSIS
  SuperMimic 长训练启动器（8~10 小时）。

.DESCRIPTION
  ══════════════════════════════════════════════════════════════════
    所有可改参数都在下面 param() 里，按用途分成了 6 组。
    改默认值 = 直接改这里；单次覆盖 = 命令行传参（优先级更高）。
  ══════════════════════════════════════════════════════════════════

  不写 max-iterations / log-interval / save-interval，脚本自动推导：

      max-iterations = 目标小时 x 3600 / 每迭代秒数
      log-interval   = 让 W&B 大约留下 LogPoints 个点
      save-interval  = 让 checkpoint 大约 SaveCount 个
      （两者都向上取成 1/2/5/10 这类好读的数字）

  脚本还会做五件事：
    1. 覆盖 PYTHONPATH（用户级变量指向 Anaconda，会污染 venv 的依赖）
    2. 探测 MSVC 工具链（torch.compile 的 C++ 回退需要 cl.exe）
    3. 检查 wandb 是否已登录、是否可写，不满足就不启动
    4. 打印完整命令与预计完成时间，确认后才开跑
    5. 把控制台输出同时写进 logs\console-*.log

  组 1  训练规模与时长
    -TargetHours      目标训练时长（小时）。默认 9。
    -SecPerIter       实测每次迭代的秒数。默认 0.33（512 envs 在 RTX 2080 Ti
                      上的稳态值）。先跑一次短训练，把日志里 "Iteration time"
                      的真实值填进来更准。
    -NumEnvs          并行环境数。默认 512。它既决定每次迭代收集多少数据，
                      也决定实际耗时——改成 8 会让训练量缩小 64 倍。

  组 2  任务与动作数据
    -TaskId           注册的任务 ID。默认 SuperMimic-GenCoord-G1。
                      换成 SuperMimic-MaxCoord-G1 会走最大坐标表示。
    -MotionFile       动作 npz（或 glob）。留空 = 用仓库自带的合成站立动作
                      assets\motions\standing_synthetic.npz。
                      本脚本总是显式传 --motion-file，所以不会走 W&B registry
                      下载；要用 registry 里的真实动捕，请直接从 train.py 跑并
                      省略这个参数。

  组 3  W&B 与 run 命名
    -RunName          W&B 上的 run 名。留空则自动生成 gencoord-<时长>h。
    -WandbProject     W&B 项目名。默认 supermimic。
    -WandbEntity      W&B entity。留空 = 读环境变量 WANDB_ENTITY，
                      仍为空则交给 wandb 默认（即登录账号自身的 entity）。
    -WandbHost        W&B 服务地址。留空则读环境变量 WANDB_BASE_URL，
                      仍为空时用官方云 https://api.wandb.ai。
                      自建实例必须显式传，例如 -WandbHost https://<你的实例>/wandb
    -Offline          未登录 wandb 时也允许启动，走 WANDB_MODE=offline
                      （本地落盘，不上传）。

  组 4  日志与存档节奏
    -LogPoints        期望 W&B 上留下多少日志点。默认 1000。
    -SaveCount        期望产出多少个 checkpoint。默认 20。
                      注意：每个 checkpoint 约 75 MB，上传是单线程且会阻塞
                      训练，这个值不要调太大。

  组 5  环境路径（一般不用动）
    -Root             项目根目录。留空 = 脚本所在目录。
    -MjlabRoot        mjlab_research 仓库目录。留空 = 与 Root 同级。
    -PythonExe        解释器路径。留空 = <Root>\.venv\Scripts\python.exe
    -TrainScript      训练入口。留空 = <Root>\src\supermimic\scripts\train.py

  组 6  模式开关
    -DryRun           只打印将要执行的命令与配置摘要，不启动训练。
    -Force            跳过启动前的确认提示。

.EXAMPLE
  .\train_10h.ps1
  默认 9 小时、512 envs、合成站立动作。

.EXAMPLE
  .\train_10h.ps1 -DryRun
  只看配置和命令，不启动。

.EXAMPLE
  .\train_10h.ps1 -TargetHours 8 -SecPerIter 0.40 -Force
  按实测耗时折算，跳过确认。

.EXAMPLE
  .\train_10h.ps1 -MotionFile 'D:\motions\walk.npz' -RunName walk-10h
  换成真实动作数据。

.EXAMPLE
  .\train_10h.ps1 -Offline -NumEnvs 256
  离线训练，降到 256 并行环境。
#>

[CmdletBinding()]
param(
  # ═══════════════════════════════════════════════════════════════
  #  组 1  训练规模与时长
  # ═══════════════════════════════════════════════════════════════
  # 目标训练时长（小时）——决定 max-iterations
  [ValidateRange(0.05, 720)]
  [double]$TargetHours = 9.0,

  # 实测每次迭代的秒数——把日志里的 Iteration time 填这里最准
  [ValidateRange(0.01, 60)]
  [double]$SecPerIter = 0.33,

  # 并行环境数。512 在 22 GB 的 2080 Ti 上约占 21.9 GB
  [ValidateRange(1, 8192)]
  [int]$NumEnvs = 512,

  # ═══════════════════════════════════════════════════════════════
  #  组 2  任务与动作数据
  # ═══════════════════════════════════════════════════════════════
  [string]$TaskId = 'SuperMimic-GenCoord-G1',

  # 留空 = assets\motions\standing_synthetic.npz（本脚本总是显式传这个参数）
  [string]$MotionFile = '',

  # ═══════════════════════════════════════════════════════════════
  #  组 3  W&B 与 run 命名
  # ═══════════════════════════════════════════════════════════════
  # 留空 = gencoord-<时长>h
  [string]$RunName = '',

  [string]$WandbProject = 'supermimic',

  # 留空 = 读 WANDB_ENTITY，仍为空则用登录账号自身的 entity
  [string]$WandbEntity = '',

  # 留空 = 读 WANDB_BASE_URL，仍为空则用官方云
  [string]$WandbHost = '',

  # 未登录时也启动，走 WANDB_MODE=offline
  [switch]$Offline,

  # ═══════════════════════════════════════════════════════════════
  #  组 4  日志与存档节奏
  # ═══════════════════════════════════════════════════════════════
  # 期望的日志点数量（决定 log-interval）
  [ValidateRange(10, 100000)]
  [int]$LogPoints = 1000,

  # 期望的 checkpoint 数量（决定 save-interval）；每个约 75 MB 且同步上传
  [ValidateRange(1, 1000)]
  [int]$SaveCount = 20,

  # ═══════════════════════════════════════════════════════════════
  #  组 5  环境路径（一般不用动）
  # ═══════════════════════════════════════════════════════════════
  # 留空 = 脚本所在目录
  [string]$Root = '',

  # 留空 = 与 Root 同级的 mjlab_research
  [string]$MjlabRoot = '',

  # 留空 = <Root>\.venv\Scripts\python.exe
  [string]$PythonExe = '',

  # 留空 = <Root>\src\supermimic\scripts\train.py
  [string]$TrainScript = '',

  # ═══════════════════════════════════════════════════════════════
  #  组 6  模式开关
  # ═══════════════════════════════════════════════════════════════
  # 只打印配置与命令，不启动训练
  [switch]$DryRun,

  # 跳过启动前的确认提示
  [switch]$Force
)

$ErrorActionPreference = 'Stop'

# ============================================================================
# 1. 解析留空的路径参数（一般不需要改这一段）
# ============================================================================

if ([string]::IsNullOrWhiteSpace($Root)) {
  $Root = $PSScriptRoot
}
$Root = (Resolve-Path $Root).Path

if ([string]::IsNullOrWhiteSpace($MjlabRoot)) {
  $MjlabRoot = Join-Path (Split-Path $Root -Parent) 'mjlab_research'
}

if ([string]::IsNullOrWhiteSpace($PythonExe)) {
  $PythonExe = Join-Path $Root '.venv\Scripts\python.exe'
}

if ([string]::IsNullOrWhiteSpace($TrainScript)) {
  $TrainScript = Join-Path $Root 'src\supermimic\scripts\train.py'
}

if ([string]::IsNullOrWhiteSpace($MotionFile)) {
  $MotionFile = Join-Path $Root 'assets\motions\standing_synthetic.npz'
}

if ([string]::IsNullOrWhiteSpace($WandbEntity)) {
  $WandbEntity = $env:WANDB_ENTITY
}

# 地址解析顺序：显式参数 > WANDB_BASE_URL > 官方云。
# 必须在下面的连通性预检之前定好，否则探测会打到一个空地址。
if ([string]::IsNullOrWhiteSpace($WandbHost)) {
  $WandbHost = if ($env:WANDB_BASE_URL) { $env:WANDB_BASE_URL } else { 'https://api.wandb.ai' }
}
$WandbHost = $WandbHost.TrimEnd('/')

if ([string]::IsNullOrWhiteSpace($RunName)) {
  $RunName = 'gencoord-{0}h' -f $TargetHours
}

# wandb.init() 会自己读这个变量，这里统一覆盖掉
$env:WANDB_BASE_URL = $WandbHost

# ============================================================================
# 2. 工具函数
# ============================================================================

function Write-Section([string]$Title) {
  Write-Host ''
  Write-Host ('-' * 72) -ForegroundColor DarkGray
  Write-Host " $Title" -ForegroundColor Cyan
  Write-Host ('-' * 72) -ForegroundColor DarkGray
}

function Fail([string]$Message) {
  Write-Host ''
  Write-Host " [错误] $Message" -ForegroundColor Red
  Write-Host ''
  exit 1
}

# 中文占两个字符宽度，用字符串长度补空格会错位，所以按显示宽度算。
function Get-DisplayWidth([string]$Text) {
  $width = 0
  foreach ($ch in $Text.ToCharArray()) {
    $code = [int]$ch
    $isWide =
      ($code -ge 0x1100 -and $code -le 0x115F) -or
      ($code -ge 0x2E80 -and $code -le 0xA4CF) -or
      ($code -ge 0xAC00 -and $code -le 0xD7A3) -or
      ($code -ge 0xF900 -and $code -le 0xFAFF) -or
      ($code -ge 0xFE30 -and $code -le 0xFE6F) -or
      ($code -ge 0xFF00 -and $code -le 0xFF60) -or
      ($code -ge 0xFFE0 -and $code -le 0xFFE6)
    $width += if ($isWide) { 2 } else { 1 }
  }
  return $width
}

function Format-Row([string]$Label, [string]$Value, [int]$Width = 18) {
  $pad = [math]::Max(0, $Width - (Get-DisplayWidth $Label))
  Write-Host (' ' + $Label + (' ' * $pad) + ': ' + $Value)
}

# 把间隔凑成 1/2/5/10 这类好读的数字：98 -> 100，4909 -> 5000。
function Round-Nice([double]$Value) {
  if ($Value -le 1) { return 1 }
  $magnitude = [math]::Pow(10, [math]::Floor([math]::Log10($Value)))
  $scaled = $Value / $magnitude
  if ($scaled -le 1.0) { $pick = 1 }
  elseif ($scaled -le 2.0) { $pick = 2 }
  elseif ($scaled -le 5.0) { $pick = 5 }
  else { $pick = 10 }
  return [int]($pick * $magnitude)
}

# 有些 W&B 实例前面的网关只放行 GET，POST 一律 405，而 wandb 建 run / 传文件
# 全靠 POST。不提前探测的话，wandb.init() 要傻等 90 秒才报 CommError。
#
# 探测点用 wandb 真正调用的 /graphql，且按“服务器是否响应 POST”判读，而不是
# 只看 2xx。官方云对空 POST 回 411、回 400/401/403 都属正常响应（说明 POST
# 能到达应用层）；只有连不上（000）或网关拒绝 POST（405）才算不可用。
# 之前探测 /api/health 且只认 2xx，导致官方云恒被误判为不可写。
function Get-WandbProbeCode {
  $graphqlUrl = $WandbHost + '/graphql'
  $body = '{"query":"{ __typename }"}'
  $code = & curl.exe -s -o NUL -w "%{http_code}" --max-time 8 -X POST $graphqlUrl `
    -H "Content-Type: application/json" -d $body 2>$null
  if (-not $code) { return '000' }
  return $code.ToString()
}

function Test-WandbWritable([string]$Code) {
  if ($Code -eq '000') { return $false }   # 根本没连上
  if ($Code -eq '405') { return $false }   # 网关只放行 GET
  return $true
}

# torch.compile 在 Triton 接不住的图上回退到 C++ 后端，需要完整的 MSVC 环境。
# 版本号随 VS 更新变化，所以按目录名取最大版本，不写死。
function Set-MsvcToolchain {
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  $vsRoot = $null
  if (Test-Path $vswhere) {
    $vsRoot = & $vswhere -latest -products * -property installationPath 2>$null
  }
  if (-not $vsRoot) {
    $vsRoot = @(
      "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools",
      "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\Community",
      "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\Professional"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
  }
  if (-not $vsRoot) {
    Write-Host ' [警告] 找不到 Visual Studio，torch.compile 的 C++ 回退可能失败' -ForegroundColor Yellow
    return
  }

  $msvcRoot = Get-ChildItem (Join-Path $vsRoot 'VC\Tools\MSVC') -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending | Select-Object -First 1
  if (-not $msvcRoot) {
    Write-Host ' [警告] 找不到 MSVC 工具链目录' -ForegroundColor Yellow
    return
  }

  $cl = Join-Path $msvcRoot.FullName 'bin\Hostx64\x64\cl.exe'
  if (-not (Test-Path $cl)) {
    Write-Host " [警告] 找不到 cl.exe：$cl" -ForegroundColor Yellow
    return
  }

  $kitsInclude = 'C:\Program Files (x86)\Windows Kits\10\Include'
  $kitsLib     = 'C:\Program Files (x86)\Windows Kits\10\Lib'
  $kitsVersion = Get-ChildItem $kitsInclude -Directory -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending | Select-Object -First 1

  $kernelInclude = @()
  $kernelLib = @()
  if ($kitsVersion) {
    $v = $kitsVersion.Name
    $kernelInclude = @(
      Join-Path $kitsInclude "$v\ucrt"
      Join-Path $kitsInclude "$v\um"
      Join-Path $kitsInclude "$v\shared"
      Join-Path $kitsInclude "$v\winrt"
      Join-Path $kitsInclude "$v\cppwinrt"
    )
    $kernelLib = @(
      Join-Path $kitsLib "$v\ucrt\x64"
      Join-Path $kitsLib "$v\um\x64"
    )
  }

  $env:CXX = $cl
  $env:INCLUDE = (@(
      (Join-Path $msvcRoot.FullName 'include'),
      (Join-Path $vsRoot 'VC\Auxiliary\VS\include')
    ) + $kernelInclude) -join ';'
  $env:LIB = (@(
      (Join-Path $msvcRoot.FullName 'lib\x64')
    ) + $kernelLib) -join ';'
  $env:LIBPATH = @(
    (Join-Path $msvcRoot.FullName 'lib\x64'),
    (Join-Path $msvcRoot.FullName 'lib\x86\store\references')
  ) -join ';'

  Write-Host " MSVC 工具链：$($msvcRoot.Name)" -ForegroundColor DarkGray
}

# wandb 0.24 把凭据写在 %USERPROFILE%\_netrc（下划线），不是老版本的 .netrc。
# `wandb status` 只回显 settings、不含凭据，所以 status 的 api_key 恒为 null，
# 不能拿它判断登录状态。
function Test-WandbLoggedIn {
  if ($env:WANDB_API_KEY) { return $true }
  foreach ($name in '_netrc', '.netrc') {
    $path = Join-Path $env:USERPROFILE $name
    if (-not (Test-Path $path)) { continue }
    $text = Get-Content -Raw $path -ErrorAction SilentlyContinue
    if ($text -match 'machine\s+\S+' -and $text -match '(password|accesstoken)\s+\S+') {
      return $true
    }
  }
  return $false
}

# ============================================================================
# 3. 推导迭代数、日志与存档间隔
# ============================================================================

$TotalSeconds  = [int]($TargetHours * 3600)
$MaxIterations = [int][math]::Floor($TotalSeconds / $SecPerIter)
$LogInterval   = [math]::Max(1, (Round-Nice ($MaxIterations / $LogPoints)))
$SaveInterval  = [math]::Max(1, (Round-Nice ($MaxIterations / $SaveCount)))
$ExpectedEnd   = (Get-Date).AddSeconds($TotalSeconds)

# ============================================================================
# 4. 预检
# ============================================================================

Write-Section '预检'

if (-not (Test-Path $PythonExe))   { Fail "找不到解释器：$PythonExe" }
if (-not (Test-Path $TrainScript)) { Fail "找不到训练脚本：$TrainScript" }
if (-not (Test-Path (Join-Path $MjlabRoot 'src'))) { Fail "找不到 mjlab：$MjlabRoot\src" }
if (-not (Test-Path $MotionFile))  { Fail "找不到动作文件：$MotionFile" }
Write-Host ' 路径检查：通过' -ForegroundColor Green

# wandb.init() 超时后进程不会退出（后台线程不退），留下占显存的僵尸。
# 那种进程会干扰下一次训练，所以启动前先查出来。
$leftovers = Get-CimInstance Win32_Process -Filter "name='python.exe'" |
  Where-Object { $_.CommandLine -and $_.CommandLine -match 'supermimic\\scripts\\train\.py' }
if ($leftovers) {
  Write-Host ''
  Write-Host ' 已有训练进程在跑（很可能是上次崩溃后没退出的）：' -ForegroundColor Red
  foreach ($proc in $leftovers) {
    Write-Host ("   PID {0}  内存 {1:N0} MB" -f $proc.ProcessId, ($proc.WorkingSetSize / 1MB))
  }
  Write-Host ''
  Write-Host ' 它占着显存，会让新训练抢不到卡。先清掉：' -ForegroundColor Yellow
  Write-Host ('   taskkill /PID {0} /F' -f ($leftovers.ProcessId -join ' /PID ')) -ForegroundColor White
  Write-Host ''
  Fail '请先结束残留的训练进程'
}
Write-Host ' 残留进程：无' -ForegroundColor Green

$wandbLogged = ($env:WANDB_API_KEY) -or (Test-WandbLoggedIn)
if (-not $wandbLogged) {
  if ($Offline) {
    Write-Host ' wandb 未登录：已按 -Offline 走本地模式' -ForegroundColor Yellow
  }
  else {
    Write-Host ''
    Write-Host ' wandb 尚未登录。先执行：' -ForegroundColor Yellow
    Write-Host "   .\.venv\Scripts\wandb.exe login --host $WandbHost" -ForegroundColor White
    Write-Host ' 或加 -Offline 参数离线训练（不上传，看不到网页曲线）' -ForegroundColor Yellow
    Write-Host ''
    Fail 'wandb 未登录，训练会在 wandb.init() 处崩溃'
  }
}
else {
  Write-Host ' wandb 登录：已就绪' -ForegroundColor Green
}

# 登录了不等于能上传。有的网关只放行 GET，POST 会 405，
# 而 wandb.init() 需要 POST，会在 90 秒后抛 CommError。
if ($Offline) {
  Write-Host ' wandb 模式：离线（不访问网络）' -ForegroundColor Yellow
}
else {
  $probeCode = Get-WandbProbeCode
  if (Test-WandbWritable $probeCode) {
    Write-Host " wandb 连通性：可上传（/graphql 探测 HTTP $probeCode）" -ForegroundColor Green
  }
  else {
    Write-Host ''
    Write-Host " wandb 服务器 ($WandbHost) 无法接受 POST（探测码 $probeCode）。" -ForegroundColor Red
    Write-Host ' 直接跑会在 wandb.init() 等 90 秒后崩溃，训练根本不会开始。' -ForegroundColor Red
    Write-Host ''
    Write-Host ' 请改用：' -ForegroundColor Yellow
    Write-Host '   .\train_10h.ps1 -Offline' -ForegroundColor White
    Write-Host ' 离线模式下曲线与 checkpoint 都写本地，只是不上传网页。' -ForegroundColor Yellow
    Write-Host ''
    Fail 'wandb 无法写入，需要 -Offline'
  }
}

# 覆盖用户级 PYTHONPATH，否则 Anaconda 的 numpy 会挡住 venv 的
$env:PYTHONPATH = (Join-Path $Root 'src') + ';' + (Join-Path $MjlabRoot 'src')
$env:WANDB_ENTITY = $WandbEntity
if ($Offline) { $env:WANDB_MODE = 'offline' }
# wandb 默认无限重试（retry.py 里 max_retries=1000000）。连不上服务端时，
# 一个失败的 graphql 调用会把训练线程卡死几分钟到几小时。
# WANDB_TEST 只影响重试次数（全包唯一引用点），设为 1 让失败立刻抛出，
# 由调用处的 try/except 接住，训练继续。
$env:WANDB_TEST = '1'

Set-MsvcToolchain

# ============================================================================
# 5. 命令与摘要
# ============================================================================

$Arguments = @(
  $TrainScript
  $TaskId
  '--num-envs',              $NumEnvs
  '--motion-file',           $MotionFile
  '--runner.wandb-project',  $WandbProject
  '--runner.run-name',       $RunName
  '--runner.max-iterations', $MaxIterations
  '--runner.log-interval',   $LogInterval
  '--runner.save-interval',  $SaveInterval
)

Write-Section '训练配置'

Format-Row '任务'             $TaskId
Format-Row '并行环境数'       $NumEnvs
Format-Row '目标时长'         ('{0} 小时 = {1} 秒' -f $TargetHours, $TotalSeconds)
Format-Row '每迭代耗时'       ('{0} 秒（估算依据）' -f $SecPerIter)
Format-Row 'max-iterations'   ('{0}  ← 自动推导' -f $MaxIterations)
Format-Row 'log-interval'     ('{0}  ← 约 {1} 个日志点' -f $LogInterval, $LogPoints)
Format-Row 'save-interval'    ('{0}  ← 约 {1} 个 checkpoint' -f $SaveInterval, $SaveCount)
Format-Row 'run 名称'         $RunName
Format-Row 'wandb 项目'       $WandbProject
Format-Row 'wandb 服务器'     $WandbHost
Format-Row '预计完成'         ('{0:yyyy-MM-dd HH:mm}' -f $ExpectedEnd)
Format-Row '动作文件'         $MotionFile
Format-Row '解释器'           $PythonExe

Write-Section '将要执行的命令'
Write-Host ''
Write-Host "  $PythonExe" -ForegroundColor Gray
Write-Host "    $TrainScript" -ForegroundColor Gray
Write-Host "    $TaskId" -ForegroundColor Gray
Write-Host "    --num-envs $NumEnvs" -ForegroundColor Gray
Write-Host "    --motion-file `"$MotionFile`"" -ForegroundColor Gray
Write-Host "    --runner.wandb-project $WandbProject" -ForegroundColor Gray
Write-Host "    --runner.run-name $RunName" -ForegroundColor Gray
Write-Host "    --runner.max-iterations $MaxIterations" -ForegroundColor Gray
Write-Host "    --runner.log-interval $LogInterval" -ForegroundColor Gray
Write-Host "    --runner.save-interval $SaveInterval" -ForegroundColor Gray
Write-Host ''

if ((Split-Path $MotionFile -Leaf) -eq 'standing_synthetic.npz') {
  Write-Host ' [注意] 动作文件是合成的「原地站立」数据。' -ForegroundColor Yellow
  Write-Host '        用它训练，机器人学到的只是站着不动。' -ForegroundColor Yellow
  Write-Host '        想得到有意义的结果，请换成真实动作数据：' -ForegroundColor Yellow
  Write-Host '          -MotionFile ''D:\motions\your_motion.npz''' -ForegroundColor White
  Write-Host ''
}
if ($NumEnvs -lt 64) {
  Write-Host (' [注意] num-envs={0} 很小，长时间训练收集的数据量约等于 512 envs 的几分钟。' -f $NumEnvs) -ForegroundColor Yellow
  Write-Host ''
}

if ($DryRun) {
  Write-Host ' -DryRun 已指定，不启动训练。' -ForegroundColor Cyan
  Write-Host ''
  exit 0
}

if (-not $Force) {
  $answer = Read-Host ' 确认启动？(y/N)'
  if ($answer -notmatch '^[yY]') {
    Write-Host ' 已取消。' -ForegroundColor DarkGray
    exit 0
  }
}

# ============================================================================
# 6. 启动
# ============================================================================

$LogDir = Join-Path $Root 'logs'
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }

# python 不经过 PowerShell 管道（管道会吞掉 Ctrl+C），日志改由 Python 侧的
# tee 写，同时过滤掉 MJWarp 的求解器溢出刷屏。
$ConsoleLog = Join-Path $LogDir ('console-{0}-{1}.log' -f $RunName, (Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'))
$env:SUPERMIMIC_CONSOLE_LOG = $ConsoleLog

Write-Section '启动'
Write-Host " 控制台日志：$ConsoleLog"
Write-Host " wandb 曲线：登录后在 $WandbProject/$RunName 查看"
Write-Host ' 中途停止：Ctrl+C（最近一次 checkpoint 已保住）'
Write-Host ''

# 不把 python 接进 PowerShell 管道：管道会吞掉 Ctrl+C，而且 ProgressBar 用 \r
# 原地刷新，逐行转发会把它拆成垃圾。让 python 直接拥有控制台即可。
Push-Location $Root
$started = Get-Date
$code = 1
try {
  & $PythonExe @Arguments
  $code = $LASTEXITCODE
}
finally {
  Pop-Location
}

# ============================================================================
# 7. 收尾
# ============================================================================

$elapsed = (Get-Date) - $started
Write-Section '结束'
Write-Host (' 退出码：{0}' -f $code)
Write-Host (' 实际耗时：{0:hh\:mm\:ss}' -f $elapsed)
Write-Host (' 控制台日志：{0}' -f $ConsoleLog)
Write-Host " 运行记录：$Root\logs"
Write-Host ''
if ($code -eq 0) {
  Write-Host ' 训练正常结束。' -ForegroundColor Green
}
else {
  Write-Host ' 训练异常退出，请检查上面的错误信息。' -ForegroundColor Red
}
Write-Host ''

exit $code
