<#
  Runs the whole environment setup, start to finish. Safe to re-run at any time:
  every step checks what already exists and only does the missing work.

    1. step1_ensure_python.ps1      Python 3.12.3 installed + on PATH
    2. step2_create_venv.py         virtual environment + VS Code interpreter
    3. step3_install_packages.py    torch (CUDA/CPU) + requirements.txt
    4. step4_download_models.py     YOLO11n-cls, ResNet18, EfficientNet-B0 weights
    5. step5_verify_environment.py  smoke test
#>
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location -LiteralPath $here

function Invoke-Native([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed ($LASTEXITCODE): $exe $($arguments -join ' ')" }
}

Write-Host "`n=== Step 1/5: Python ===" -ForegroundColor Cyan
$basePython = & (Join-Path $here 'step1_ensure_python.ps1') | Select-Object -Last 1
if (-not $basePython) { throw 'Step 1 did not return a Python path.' }

Write-Host "`n=== Step 2/5: Virtual environment ===" -ForegroundColor Cyan
Invoke-Native $basePython @((Join-Path $here 'step2_create_venv.py'))
$venvPython = (& $basePython (Join-Path $here 'setup_config.py') | Select-Object -Last 1).Trim()

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

Write-Host "`n=== Step 3/5: Packages ===" -ForegroundColor Cyan
Invoke-Native $venvPython @((Join-Path $here 'step3_install_packages.py'))

Write-Host "`n=== Step 4/5: Pretrained models ===" -ForegroundColor Cyan
Invoke-Native $venvPython @((Join-Path $here 'step4_download_models.py'))

Write-Host "`n=== Step 5/5: Verify ===" -ForegroundColor Cyan
Invoke-Native $venvPython @((Join-Path $here 'step5_verify_environment.py'))

Write-Host "`nSetup complete. Interpreter: $venvPython" -ForegroundColor Green
