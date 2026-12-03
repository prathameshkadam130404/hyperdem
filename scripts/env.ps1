# D-Drive-Only Storage & Cache Isolation Bootstrap for hyperdem
# Dot-source before running any uv, python, pytest, ruff, mypy, or pre-commit command:
#   . .\scripts\env.ps1

$ErrorActionPreference = "Stop"

$CacheRoot = "D:\QMLA\.cache"
$SubDirs = @(
    "uv",
    "uv-python",
    "uv-tools",
    "pip",
    "tmp",
    "huggingface",
    "huggingface\hub",
    "torch",
    "torchinductor",
    "triton",
    "pre-commit",
    "xdg",
    "matplotlib"
)

foreach ($Sub in $SubDirs) {
    $Target = Join-Path $CacheRoot $Sub
    if (-not (Test-Path -LiteralPath $Target)) {
        New-Item -ItemType Directory -Path $Target -Force | Out-Null
    }
}

$env:UV_CACHE_DIR = "D:\QMLA\.cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "D:\QMLA\.cache\uv-python"
$env:UV_TOOL_DIR = "D:\QMLA\.cache\uv-tools"
$env:PIP_CACHE_DIR = "D:\QMLA\.cache\pip"
$env:TEMP = "D:\QMLA\.cache\tmp"
$env:TMP = "D:\QMLA\.cache\tmp"
$env:HF_HOME = "D:\QMLA\.cache\huggingface"
$env:HF_HUB_CACHE = "D:\QMLA\.cache\huggingface\hub"
$env:TORCH_HOME = "D:\QMLA\.cache\torch"
$env:TORCHINDUCTOR_CACHE_DIR = "D:\QMLA\.cache\torchinductor"
$env:TRITON_CACHE_DIR = "D:\QMLA\.cache\triton"
$env:PRE_COMMIT_HOME = "D:\QMLA\.cache\pre-commit"
$env:XDG_CACHE_HOME = "D:\QMLA\.cache\xdg"
$env:MPLCONFIGDIR = "D:\QMLA\.cache\matplotlib"
