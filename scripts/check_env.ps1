<#
.SYNOPSIS
    Read-only environment self-check for IndexTTS (fast, no heavy library cold imports).
.DESCRIPTION
    Checks portable Python, bundled FFmpeg, core package metadata (via .dist-info),
    model checkpoints, GPU (via nvidia-smi), data config, and default port occupancy.
    Purely read-only; returns exit code 0 when ready, 1 when blocked/missing required items.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$repoRoot = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $repoRoot "01_runtime"
$dataDir = Join-Path $repoRoot "02_data_and_artifacts\data"

$missingRequired = New-Object System.Collections.Generic.List[string]
$warnings = New-Object System.Collections.Generic.List[string]

Write-Host "=== IndexTTS Read-Only Environment Self-Check ==="
Write-Host "Workspace : $repoRoot"

# 1. Portable Python
$pythonExe = Join-Path $runtimeDir "python.exe"
if (Test-Path $pythonExe) {
    $pyVer = (& $pythonExe -B --version 2>&1) | Out-String
    $pyExit = $LASTEXITCODE
    if ($pyExit -eq 0) {
        Write-Host "[OK]   Python      : $($pyVer.Trim()) ($pythonExe)"
    } else {
        $missingRequired.Add("python.exe execution failed (exit=$pyExit)")
        Write-Host "[FAIL] Python      : execution failed (exit=$pyExit)"
    }
} else {
    $missingRequired.Add("01_runtime/python.exe")
    Write-Host "[FAIL] Python      : missing ($pythonExe)"
}

# 2. Bundled FFmpeg
$ffmpegExe = Join-Path $runtimeDir "ffmpeg\bin\ffmpeg.exe"
if (Test-Path $ffmpegExe) {
    Write-Host "[OK]   FFmpeg      : $ffmpegExe"
} else {
    $missingRequired.Add("01_runtime/ffmpeg/bin/ffmpeg.exe")
    Write-Host "[FAIL] FFmpeg      : missing ($ffmpegExe)"
}

# 3. Core Python packages (metadata-only check via site-packages/*.dist-info and *.egg-info, zero cold imports)
$sitePackages = Join-Path $runtimeDir "Lib\site-packages"
$requiredPkgs = @("torch", "torchaudio", "gradio", "transformers", "sentencepiece", "omegaconf", "librosa", "scipy", "numpy", "psutil")
$missingPkgs = New-Object System.Collections.Generic.List[string]
$foundPkgs = New-Object System.Collections.Generic.List[string]

if (Test-Path $sitePackages) {
    $metaEntries = Get-ChildItem -Path $sitePackages -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -imatch "\.(dist-info|egg-info)$" } |
        Select-Object -ExpandProperty Name
    foreach ($pkg in $requiredPkgs) {
        $pattern = "^" + [regex]::Escape($pkg) + "-.+\.(dist-info|egg-info)$"
        $match = $metaEntries | Where-Object { $_ -imatch $pattern } | Select-Object -First 1
        if ($match) {
            $ver = ($match -replace "\.(dist-info|egg-info)$", "") -replace ("^" + [regex]::Escape($pkg) + "-"), ""
            $foundPkgs.Add("${pkg}==${ver}")
        } else {
            $missingPkgs.Add($pkg)
            $missingRequired.Add("python-pkg:$pkg")
        }
    }
    if ($missingPkgs.Count -eq 0) {
        Write-Host "[OK]   Packages    : $($foundPkgs.Count)/$($requiredPkgs.Count) present ($($foundPkgs -join ', '))"
    } else {
        Write-Host "[FAIL] Packages    : missing [$($missingPkgs -join ', ')]"
    }
} else {
    $missingRequired.Add("01_runtime/Lib/site-packages")
    Write-Host "[FAIL] Packages    : site-packages directory missing"
}

# 4. Model checkpoints & config
$ckptDir = Join-Path $runtimeDir "checkpoints"
$requiredWeights = @(
    "config.yaml",
    "bpe.model",
    "unigram_12000.vocab",
    "dvae.pth",
    "gpt.pth",
    "bigvgan_generator.pth"
)
$missingWeights = New-Object System.Collections.Generic.List[string]
$presentWeights = New-Object System.Collections.Generic.List[string]

foreach ($f in $requiredWeights) {
    $full = Join-Path $ckptDir $f
    if (Test-Path $full) {
        $sizeMb = [math]::Round((Get-Item $full).Length / 1MB, 1)
        $presentWeights.Add("${f}(${sizeMb}MB)")
    } else {
        $missingWeights.Add($f)
        $missingRequired.Add("checkpoint:$f")
    }
}
if ($missingWeights.Count -eq 0) {
    Write-Host "[OK]   Checkpoints : $($presentWeights.Count)/$($requiredWeights.Count) present ($($presentWeights -join ', '))"
} else {
    Write-Host "[FAIL] Checkpoints : missing [$($missingWeights -join ', ')]"
}

# 5. GPU check via nvidia-smi (fast, avoids torch CUDA cold init)
$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $gpuOut = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1) | Out-String
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($gpuOut)) {
        Write-Host "[OK]   GPU         : $($gpuOut.Trim())"
    } else {
        $warnings.Add("nvidia-smi returned exit=$LASTEXITCODE (GPU inference may fall back to CPU)")
        Write-Host "[WARN] GPU         : nvidia-smi failed (exit=$LASTEXITCODE)"
    }
} else {
    $warnings.Add("nvidia-smi not found (GPU inference unavailable; CPU fallback is slow)")
    Write-Host "[WARN] GPU         : nvidia-smi not found"
}

# 6. Data directory & app_config.json
$appCfg = Join-Path $dataDir "app_config.json"
if (Test-Path $appCfg) {
    Write-Host "[OK]   Data Config : $appCfg"
} else {
    $warnings.Add("02_data_and_artifacts/data/app_config.json not initialized yet (auto-created on first run)")
    Write-Host "[WARN] Data Config : not found ($appCfg)"
}

# 7. External services / default port occupancy (read-only)
$portsToCheck = @(9872, 9874)
$occupied = New-Object System.Collections.Generic.List[string]
foreach ($p in $portsToCheck) {
    $conn = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) {
        $occupied.Add("${p}(PID=$($conn.OwningProcess))")
    }
}
if ($occupied.Count -eq 0) {
    Write-Host "[OK]   Ports       : 9872 (webui), 9874 (app) are free"
} else {
    $warnings.Add("default ports in use: $($occupied -join ', ')")
    Write-Host "[WARN] Ports       : in use [$($occupied -join ', ')]"
}

# 8. Optional external services note
Write-Host "[INFO] External    : Local standalone app (no DB/Redis/API key required)"

$sw.Stop()
$elapsed = [math]::Round($sw.Elapsed.TotalSeconds, 2)

Write-Host "-------------------------------------------------"
Write-Host "MISSING_REQUIRED=$($missingRequired.Count)"
if ($missingRequired.Count -gt 0) {
    Write-Host "MISSING_LIST=$($missingRequired -join '; ')"
}
Write-Host "WARNINGS=$($warnings.Count)"
if ($warnings.Count -gt 0) {
    Write-Host "WARNING_LIST=$($warnings -join '; ')"
}
Write-Host "ELAPSED_SEC=$elapsed"

if ($missingRequired.Count -gt 0) {
    Write-Host "STATUS=BLOCKED"
    exit 1
} elseif ($warnings.Count -gt 0) {
    Write-Host "STATUS=DEGRADED"
    exit 0
} else {
    Write-Host "STATUS=OK"
    exit 0
}
