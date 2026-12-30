<#
.SYNOPSIS
  在 NVIDIA 机器上装好运行环境：主后端 .venv（onnxruntime-gpu）+ 双目 .venv_las（torch CUDA）+ LAS2 权重，最后跑自检。
.DESCRIPTION
  只动仓库目录里的 .venv、.venv_las、las_ckpt，不改系统 Python、不装驱动、不装 CUDA Toolkit。
  可重复运行：已装好的部分会直接跳过。下载量约 5-6 GB。
  环境原来就在的话，改动前会把依赖清单存到 build\，并给出恢复命令。
.PARAMETER Cuda
  cu130（默认，RTX 20 系及以上，驱动 580+）或 cu126（驱动暂时升不了时使用。GTX 10 系只能尝试 eager，性能未验证）。
.PARAMETER Device
  只影响本次自检用哪块卡：auto / cuda:0 / cuda:1，编号与 nvidia-smi 一致。
.PARAMETER HfEndpoint
  Hugging Face 地址，访问不了官网时可换镜像；权重会校验 SHA-256，换源不影响可信度。
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup_nvidia.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\setup_nvidia.ps1 -Device cuda:1
#>
[CmdletBinding()]
param(
    [ValidateSet("cu130", "cu126")][string]$Cuda = "cu130",
    [string]$Device = "auto",
    [string]$HfEndpoint = "https://huggingface.co",
    [switch]$SkipCheck
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

$TorchVersion = "2.14.1"
$VisionVersion = "0.29.1"
$PythonVersion = "3.12"
$WeightsSha256 = "c41b61efce9b36e6b8b38b580421cd20cc9e84a47f0f45361767281938f69696"
# onnxruntime-gpu 1.27 起按 CUDA 13 构建，1.26 及以前是 CUDA 12。
$OrtSpec = if ($Cuda -eq "cu130") { "onnxruntime-gpu[cuda,cudnn]>=1.27,<2" } else { "onnxruntime-gpu[cuda,cudnn]>=1.21,<1.27" }
$MinDriver = if ($Cuda -eq "cu130") { 580 } else { 528 }

function Step([string]$Text) { Write-Host "`n== $Text" -ForegroundColor Cyan }
function Fail([string]$Text) { Write-Host "[错误] $Text" -ForegroundColor Red; exit 1 }
function Run([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { Fail "命令失败（退出码 $LASTEXITCODE）：$Exe $($Arguments -join ' ')" }
}
function Test-Package([string]$Py, [string]$Pkg) {
    if (-not (Test-Path $Py)) { return $false }
    $lines = @(& uv pip freeze --python $Py)
    if ($LASTEXITCODE -ne 0) { return $false }
    $pat = "^$([regex]::Escape($Pkg))(?===| @)"
    return [bool]($lines | Where-Object { $_ -imatch $pat } | Select-Object -First 1)
}
function Test-ModuleReady([string]$Py, [string]$Module) {
    if (-not (Test-Path $Py)) { return $false }
    & $Py -c "import importlib.util, os, sys; s = importlib.util.find_spec(sys.argv[1]); sys.exit(0 if (s and s.origin and os.path.isfile(s.origin)) else 1)" $Module | Out-Null
    return $LASTEXITCODE -eq 0
}
function Ensure-ReinstallArgs([string]$Py, [string]$OldPkg, [string]$NewPkg, [string]$Module) {
    # 两个包共用同一模块目录时，卸载旧包会删掉共享文件；若新包已存在或上次重装中途失败，
    # 仅靠元数据检查会跳过恢复，因此同时校验替代模块文件是否完整，按需强制重装。
    $uninstalled = $false
    if (Test-Package $Py $OldPkg) {
        Run "uv" @("pip", "uninstall", "--python", $Py, $OldPkg)
        $uninstalled = $true
    }
    if ((Test-Package $Py $NewPkg) -and ($uninstalled -or -not (Test-ModuleReady $Py $Module))) {
        return @("--reinstall-package", $NewPkg)
    }
    return @()
}

# 依赖是就地替换的，装坏了或自检不过都不会自动复原，所以改动前先把原来的清单存下来。
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
function Backup-Env([string]$Py, [string]$Name) {
    if (-not (Test-Path $Py)) { return }
    $lines = @(& uv pip freeze --python $Py)
    if ($LASTEXITCODE -ne 0) { Fail "读不出 $Name 现有的依赖清单，已停止，环境没有改动。" }
    if ($lines.Count -eq 0) { return }
    $file = Join-Path $Root "build\$Name-before-$Stamp.txt"
    [IO.File]::WriteAllLines($file, [string[]]$lines)
    # torch 的 +xpu / +cuXXX 版不在 PyPI 上，恢复时要带上它自己的源。
    $torch = $lines | Where-Object { $_ -match '^torch==[^+]+\+(\w+)' } | Select-Object -First 1
    $index = if ($torch -match '\+(\w+)') { " --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/$($Matches[1])" } else { "" }
    Write-Host "  原依赖清单：$file"
    Write-Host "  想退回原环境时运行：uv pip sync --python `"$Py`"$index `"$file`""
}

function Remove-IncompatibleCudaPackages([string]$Py) {
    # 仅清理此项目虚拟环境内另一代 CUDA 的运行库，避免 ORT 预加载到旧 DLL。
    $oldSuffix = if ($Cuda -eq "cu130") { "cu12" } else { "cu13" }
    $packages = @(& uv pip freeze --python $Py)
    if ($LASTEXITCODE -ne 0) { Fail "无法检查 $Py 的 CUDA 依赖。" }
    $oldPackages = @(
        foreach ($line in $packages) {
            if ($line -match "^(nvidia-[a-z0-9_-]+-$oldSuffix)(?:==| @)") { $Matches[1] }
        }
    )
    if ($oldPackages.Count -gt 0) {
        Run "uv" (@("pip", "uninstall", "--python", $Py) + $oldPackages)
    }
}

Step "检查显卡与驱动"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "找不到 nvidia-smi，请先安装 NVIDIA 驱动。" }
$gpus = @(& nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader)
if ($LASTEXITCODE -ne 0 -or $gpus.Count -eq 0) { Fail "nvidia-smi 没有返回显卡信息。" }
$gpus | ForEach-Object { Write-Host "  $_" }
$driver = [int](($gpus[0] -split ",")[-1].Trim() -split "\.")[0]
if ($driver -lt $MinDriver) { Fail "驱动 $driver 太旧，$Cuda 需要 $MinDriver 以上。请升级驱动，或改用 -Cuda cu126。" }

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { Fail "需要 uv。请先运行：winget install astral-sh.uv，然后重开终端再执行本脚本。" }

Step "主后端 .venv（采集、检测、导航）"
New-Item -ItemType Directory -Force (Join-Path $Root "build") | Out-Null
$MainPy = Join-Path $Root ".venv\Scripts\python.exe"
Backup-Env $MainPy "venv"
if (-not (Test-Path $MainPy)) { Run "uv" @("venv", "--python", $PythonVersion, ".venv") }
# 依赖以 pyproject.toml 为准，uv.lock 只用来约束版本（按 pyproject.toml 安装，避免遗漏平台条件依赖或 extras）。
$Lock = Join-Path $Root "build\nvidia-constraints.txt"
Run "uv" @("export", "--quiet", "--frozen", "--no-dev", "--no-emit-project", "--no-hashes", "--format", "requirements-txt", "--output-file", $Lock)
# 旧环境若装过 opencv-python-headless，卸掉并按模块完整性强制重装 contrib 版（两者共用 cv2 目录，见 pyproject.toml）。
$MainInstallArgs = @("pip", "install", "--python", $MainPy, "-r", "pyproject.toml", "-c", $Lock) +
    @(Ensure-ReinstallArgs $MainPy "opencv-python-headless" "opencv-contrib-python-headless" "cv2")
Run "uv" $MainInstallArgs
# CPU 版与 GPU 版共用同一个 onnxruntime 目录，并存会互相覆盖，必须先卸掉；
# 若原本同时装了 GPU 版或上次重装失败，须强制重装以恢复共享文件。
Remove-IncompatibleCudaPackages $MainPy
$OrtArgs = @("pip", "install", "--python", $MainPy, "-c", $Lock, $OrtSpec) +
    @(Ensure-ReinstallArgs $MainPy "onnxruntime" "onnxruntime-gpu" "onnxruntime")
Run "uv" $OrtArgs

Step "双目 .venv_las（PyTorch $TorchVersion + $Cuda）"
$LasPy = Join-Path $Root ".venv_las\Scripts\python.exe"
Backup-Env $LasPy "venv_las"
if (-not (Test-Path $LasPy)) { Run "uv" @("venv", "--python", $PythonVersion, ".venv_las") }
# 若是从 XPU / 旧依赖切过来的已有 .venv_las，先清掉会与 triton-windows / contrib cv2 撞目录的旧包，
# 并跨失败重跑持续校验替代模块完整性，必要时强制重装。
Remove-IncompatibleCudaPackages $LasPy
$LasReinstall = @(Ensure-ReinstallArgs $LasPy "pytorch-triton-xpu" "triton-windows" "triton") +
    @(Ensure-ReinstallArgs $LasPy "opencv-python-headless" "opencv-contrib-python-headless" "cv2")
# 带上本地版本号（+cu130），否则已装的 CPU / XPU 版会被当成「版本已满足」而跳过。
Run "uv" @("pip", "install", "--python", $LasPy, "torch==$TorchVersion+$Cuda", "torchvision==$VisionVersion+$Cuda",
    "--index-url", "https://download.pytorch.org/whl/$Cuda")
# torch 2.14 配 Triton 3.8；torch.compile 靠它，缺了会自动退回 eager。
# 同时钉住 torch/torchvision 并带上 PyTorch 源，避免 timm 的依赖解析把 CUDA 版替换成 PyPI CPU 版。
Run "uv" (@("pip", "install", "--python", $LasPy, "torch==$TorchVersion+$Cuda", "torchvision==$VisionVersion+$Cuda",
    "timm>=1.0,<2", "numpy>=1.26,<3", "opencv-contrib-python-headless>=4.10,<5", "triton-windows>=3.8,<3.9",
    "--index-strategy", "unsafe-best-match", "--extra-index-url", "https://download.pytorch.org/whl/$Cuda") + $LasReinstall)

Step "LAS2-M 权重"
$Weights = Join-Path $Root "las_ckpt\LAS2_M.pth"
function Test-Weights([string]$Path) {
    (Test-Path $Path) -and ((Get-FileHash $Path -Algorithm SHA256).Hash.ToLowerInvariant() -eq $WeightsSha256)
}
if (Test-Weights $Weights) {
    Write-Host "  已存在且校验通过"
} else {
    New-Item -ItemType Directory -Force (Split-Path $Weights) | Out-Null
    $Part = "$Weights.part"
    $ProgressPreference = "SilentlyContinue"
    $Url = "$($HfEndpoint.TrimEnd('/'))/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_M.pth"
    Write-Host "  下载 $Url"
    try { Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Part } catch { Fail "权重下载失败：$($_.Exception.Message)" }
    if (-not (Test-Weights $Part)) {
        Remove-Item $Part -Force
        Fail "权重 SHA-256 不符，已丢弃。上游可能更新了文件，请核对 THIRD_PARTY_NOTICES.md 里记录的哈希。"
    }
    Move-Item -Force $Part $Weights
    Write-Host "  校验通过"
}

if (-not $SkipCheck) {
    $env:NEKO_LAS_DEVICE = $Device
    $env:PYTHONUTF8 = "1"
    Step "自检：双目（首次含编译，可能要几分钟）"
    & $LasPy -m backend.gpu_selfcheck stereo
    $StereoOk = $LASTEXITCODE -eq 0
    Step "自检：人物检测"
    & $MainPy -m backend.gpu_selfcheck detector
    $DetectorOk = $LASTEXITCODE -eq 0
    if (-not ($StereoOk -and $DetectorOk)) { Fail "自检没有全部通过，请把上面的输出发出来排查；想先退回原环境，用上面「想退回原环境时运行」那行命令。" }
}

Step "完成"
Write-Host "启动后端：.\.venv\Scripts\python.exe backend\process.py --standalone --open-ui"
if ($gpus.Count -gt 1) {
    Write-Host "多显卡：启动前设 `$env:NEKO_LAS_DEVICE = `"cuda:1`" 可让双目跑在另一块卡上（编号同 nvidia-smi）。"
}
