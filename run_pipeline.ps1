<#
  Runs the pipeline from the repository root, on any Windows machine.

    run_pipeline.bat                 # everything: 02 setup, 03 ... 08 (not 09, which is a server)
    run_pipeline.bat 05 06           # only these stages
    run_pipeline.bat 07 08           # e.g. (re)train and evaluate
    run_pipeline.bat 09              # start the local web demo at http://127.0.0.1:8000 (Ctrl+C to stop)

  Stages:  02 environment setup | 03 data extraction | 04 dataset curation | 05 data splitting
           06 data augmentation | 07 model training    | 08 model evaluation (+ overfitting check)
           09 inference web demo

  Every stage is idempotent, so re-running is always safe: finished work is skipped.
  The runner finds the virtual environment itself - no paths to edit, nothing machine specific.
#>
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Stages)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location -LiteralPath $root

$stageScripts = [ordered]@{
    '03' = @('03 Data Extraction\extract_data.py')
    '04' = @('04 Dataset Curation\curate_dataset.py')
    '05' = @('05 Data Splitting\split_data.py')
    '06' = @('06 Data Augmentation\augment_data.py')
    '07' = @('07 Model Training\train_models.py')
    '08' = @('08 Model Evaluation\evaluate_models.py', '08 Model Evaluation\check_overfitting.py')
    '09' = @('09 Inference\app.py')          # starts the local web demo; runs until you press Ctrl+C
}
$valid = @('02') + @($stageScripts.Keys)

# Stage 09 is a server that never finishes, so "everything" means 02-08; start the demo with: run_pipeline.bat 09
if (-not $Stages -or $Stages.Count -eq 0) { $Stages = @($valid | Where-Object { $_ -ne '09' }) }
$Stages = @($Stages | ForEach-Object { "$_".Trim().PadLeft(2, '0') })
foreach ($s in $Stages) {
    if ($valid -notcontains $s) { throw "Unknown stage '$s'. Valid stages: $($valid -join ', ')" }
}
$selected = @($valid | Where-Object { $Stages -contains $_ })     # always run in pipeline order

function Invoke-Native([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed ($LASTEXITCODE): $exe $($arguments -join ' ')" }
}

# 02 builds/updates the environment; every other stage needs the venv interpreter it produces.
if ($selected -contains '02') {
    Write-Host "`n=== Stage 02: Environment setup ===" -ForegroundColor Cyan
    & (Join-Path $root '02 Environment Setup\run_setup.ps1')
}

$basePython = & (Join-Path $root '02 Environment Setup\step1_ensure_python.ps1') | Select-Object -Last 1
$venvPython = (& $basePython (Join-Path $root '02 Environment Setup\setup_config.py') | Select-Object -Last 1).Trim()
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "The virtual environment does not exist yet. Run 'run_pipeline.bat 02' first."
}
$env:PYTHONUTF8 = '1'

foreach ($stage in $selected | Where-Object { $_ -ne '02' }) {
    Write-Host "`n=== Stage $stage ===" -ForegroundColor Cyan
    foreach ($script in $stageScripts[$stage]) {
        Invoke-Native $venvPython @((Join-Path $root $script))
    }
}

Write-Host "`nDone: stages $($selected -join ', ')." -ForegroundColor Green
