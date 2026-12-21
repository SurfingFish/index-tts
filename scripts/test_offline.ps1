<#
.SYNOPSIS
    Fast offline test suite for IndexTTS (no GPU, no model weights, no network).
.DESCRIPTION
    Runs existing pure-offline tests in 01_runtime/tests plus scripts/test_offline_smoke.py.
    Fails with non-zero exit code on any test failure or timeout.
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
$pythonExe = Join-Path $runtimeDir "python.exe"

if (-not (Test-Path $pythonExe)) {
    Write-Error "Missing portable Python: $pythonExe"
    exit 1
}

$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPATH = "$runtimeDir;$PSScriptRoot"

$targets = @(
    "tests.test_config_manager",
    "tests.test_voice_library",
    "tests.test_voice_upload_scenarios",
    "tests.test_issue1_completeness.TestIssue1CompletenessE2E.test_retry_and_clause_split_fallback_recovers_truncated_sentence",
    "test_offline_smoke"
)

Write-Host "=== IndexTTS Fast Offline Test Suite ==="
Write-Host "Python  : $pythonExe"
Write-Host "Targets : $($targets.Count) modules/cases"

Push-Location $runtimeDir
try {
    & $pythonExe -B -m unittest -v @targets
    $testExit = $LASTEXITCODE
} finally {
    Pop-Location
}

$sw.Stop()
$elapsed = [math]::Round($sw.Elapsed.TotalSeconds, 2)
Write-Host "ELAPSED_SEC=$elapsed"
Write-Host "EXIT_CODE=$testExit"
exit $testExit
