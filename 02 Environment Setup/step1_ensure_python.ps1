<#
  Step 1 - make sure Python 3.12.3 (or a newer 3.12.x patch) is installed and on PATH.

  Idempotent: if a suitable Python already exists nothing is downloaded or installed.
  Per-user install, so no admin rights are needed.
  Writes ONLY the python.exe path to the output stream (logs go through Write-Host).
#>
[CmdletBinding()]
param([string]$RequiredVersion = '3.12.3')

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # progress bar makes Invoke-WebRequest very slow in PS 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$required = [version]$RequiredVersion

function Log([string]$msg) { Write-Host "[python] $msg" }

function Get-PythonVersion([string]$exe) {
    if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { return $null }
    if ($exe -like '*\WindowsApps\*') { return $null }          # Microsoft Store stub, not a real Python
    try {
        $out = & $exe -c "import sys; print('.'.join(map(str, sys.version_info[:3])))" 2>$null
        if ($LASTEXITCODE -eq 0 -and "$out".Trim() -match '^\d+\.\d+\.\d+$') { return [version]"$out".Trim() }
    } catch { }
    return $null
}

function Test-Acceptable($v) {
    return ($null -ne $v) -and $v.Major -eq $required.Major -and $v.Minor -eq $required.Minor -and $v -ge $required
}

function Find-Python {
    $candidates = New-Object System.Collections.Generic.List[string]

    # 1) py launcher
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        try {
            $p = & $launcher.Source "-$($required.Major).$($required.Minor)" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { $candidates.Add("$p".Trim()) }
        } catch { }
    }
    # 2) registry (PEP 514)
    foreach ($hive in 'HKCU:', 'HKLM:') {
        $key = "$hive\Software\Python\PythonCore\$($required.Major).$($required.Minor)\InstallPath"
        if (Test-Path $key) {
            $item = Get-ItemProperty $key
            if ($item.ExecutablePath) { $candidates.Add($item.ExecutablePath) }
            elseif ($item.'(default)') { $candidates.Add((Join-Path $item.'(default)' 'python.exe')) }
        }
    }
    # 3) anything called python on PATH
    Get-Command python -All -ErrorAction SilentlyContinue | ForEach-Object { $candidates.Add($_.Source) }
    # 4) well-known install folders
    $candidates.Add((Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'))
    $candidates.Add((Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.12-64\python.exe'))
    $candidates.Add((Join-Path $env:ProgramFiles 'Python312\python.exe'))

    $best = $null; $bestVersion = $null
    foreach ($c in ($candidates | Where-Object { $_ } | Select-Object -Unique)) {
        $v = Get-PythonVersion $c
        if ((Test-Acceptable $v) -and (($null -eq $bestVersion) -or $v -gt $bestVersion)) { $best = $c; $bestVersion = $v }
    }
    return $best
}

function Install-Python {
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'amd64' }
    $name = "python-$RequiredVersion-$arch.exe"
    $url = "https://www.python.org/ftp/python/$RequiredVersion/$name"
    $dir = Join-Path $env:TEMP 'mpc-python-installer'
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $installer = Join-Path $dir $name

    $valid = $false
    if (Test-Path $installer) {   # reuse a previous download only if its signature is still valid
        $sig = Get-AuthenticodeSignature $installer
        $valid = ($sig.Status -eq 'Valid' -and $sig.SignerCertificate.Subject -match 'Python Software Foundation')
    }
    if (-not $valid) {
        for ($attempt = 1; $attempt -le 3 -and -not $valid; $attempt++) {
            Log "Downloading $url (attempt $attempt/3)"
            $part = "$installer.part"
            try {
                Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
                Move-Item -Force $part $installer
                $sig = Get-AuthenticodeSignature $installer
                $valid = ($sig.Status -eq 'Valid' -and $sig.SignerCertificate.Subject -match 'Python Software Foundation')
                if (-not $valid) { Remove-Item -Force $installer; Log "Installer signature check failed ($($sig.Status))." }
            } catch {
                Log "Download failed: $($_.Exception.Message)"
                Start-Sleep -Seconds (2 * $attempt)
            }
        }
        if (-not $valid) { throw "Could not download a validly signed Python installer from $url" }
    }

    Log 'Installing Python for the current user (silent, adds to PATH)...'
    $installArgs = @('/quiet', 'InstallAllUsers=0', 'PrependPath=1', 'Include_launcher=1', 'Include_test=0', 'Include_doc=0', 'Shortcuts=0')
    $proc = Start-Process -FilePath $installer -ArgumentList $installArgs -Wait -PassThru
    if ($proc.ExitCode -notin 0, 3010) { throw "Python installer failed with exit code $($proc.ExitCode)" }

    # make the new PATH visible to this process
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}

function ConvertTo-NormalPath([string]$p) { return $p.Trim().TrimEnd('\').ToLowerInvariant() }

function Add-ToPath([string[]]$dirs) {
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $entries = @(); if ($userPath) { $entries = @($userPath -split ';' | Where-Object { $_ }) }
    $known = @($entries | ForEach-Object { ConvertTo-NormalPath $_ })
    $added = @()
    foreach ($d in $dirs) {
        if ((Test-Path $d) -and ($known -notcontains (ConvertTo-NormalPath $d))) { $added += $d }
    }
    if ($added.Count -gt 0) {
        [Environment]::SetEnvironmentVariable('Path', (($added + $entries) -join ';'), 'User')
        Log "Added to user PATH: $($added -join ', ')"
    }
    $procKnown = @($env:Path -split ';' | Where-Object { $_ } | ForEach-Object { ConvertTo-NormalPath $_ })
    foreach ($d in $dirs) {
        if ((Test-Path $d) -and ($procKnown -notcontains (ConvertTo-NormalPath $d))) { $env:Path = "$d;$env:Path" }
    }
}

# ------------------------------------------------------------------------------ main
$pythonExe = Find-Python
if ($pythonExe) {
    Log "Found Python $(Get-PythonVersion $pythonExe) at $pythonExe - no install needed."
} else {
    Log "Python $RequiredVersion (3.12.x >= $RequiredVersion) not found."
    Install-Python
    $pythonExe = Find-Python
    if (-not $pythonExe) { throw "Python $RequiredVersion was installed but could not be located. Open a new terminal and re-run." }
    Log "Installed Python $(Get-PythonVersion $pythonExe) at $pythonExe"
}

# Make sure `python` on PATH resolves to an acceptable 3.12 - otherwise put this one first.
$onPath = Get-Command python -ErrorAction SilentlyContinue
if ($onPath -and (Test-Acceptable (Get-PythonVersion $onPath.Source))) {
    Log "'python' on PATH already resolves to a suitable interpreter ($($onPath.Source))."
} else {
    $pyDir = Split-Path $pythonExe -Parent
    Add-ToPath @($pyDir, (Join-Path $pyDir 'Scripts'))
}

Write-Output $pythonExe
