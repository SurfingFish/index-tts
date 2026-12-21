<#
.SYNOPSIS
    Isolated main-flow verification for IndexTTS WebUI and CLI.
.DESCRIPTION
    1. Verifies CLI dry-run (indextts/cli.py --help) with hard timeout.
    2. Starts 01_runtime/webui.py on an isolated port with isolated temp config & temp dirs.
    3. Probes HTTP readiness (/ and /config) with hard timeout.
    4. Always kills the full child process tree, removes temp dirs, and verifies git status cleanliness.
#>
[CmdletBinding()]
param(
    [int]$Port = 19872,
    [int]$TimeoutSec = 45
)

$ErrorActionPreference = "Stop"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$repoRoot = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $repoRoot "01_runtime"
$pythonExe = Join-Path $runtimeDir "python.exe"
$webuiScript = Join-Path $runtimeDir "webui.py"
$cliScript = Join-Path $runtimeDir "indextts\cli.py"

if (-not (Test-Path $pythonExe)) {
    Write-Error "Missing portable Python: $pythonExe"
    exit 1
}

# Snapshot git status before verification
Push-Location $repoRoot
$gitBefore = (& git status --porcelain 2>&1) | Out-String
Pop-Location

# Ensure target isolated port is free
$existingConn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($existingConn) {
    Write-Error "Isolated port $Port is already occupied by PID $($existingConn.OwningProcess). Pass a different -Port."
    exit 1
}

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("indextts_verify_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null
$stdoutLog = Join-Path $tmpRoot "webui_stdout.log"
$stderrLog = Join-Path $tmpRoot "webui_stderr.log"
$isolatedCfg = Join-Path $tmpRoot "app_config.json"
$gradioTmp = Join-Path $tmpRoot "gradio_tmp"
New-Item -ItemType Directory -Path $gradioTmp -Force | Out-Null

$proc = $null
$cliOk = $false
$webuiOk = $false
$httpStatus = 0
$configStatus = 0
$failReason = ""

# Save env vars to restore cleanly
$envBackup = @{
    PYTHONUTF8 = $env:PYTHONUTF8
    PYTHONDONTWRITEBYTECODE = $env:PYTHONDONTWRITEBYTECODE
    GRADIO_ANALYTICS_ENABLED = $env:GRADIO_ANALYTICS_ENABLED
    GRADIO_TEMP_DIR = $env:GRADIO_TEMP_DIR
    INDEXTTS_HOST = $env:INDEXTTS_HOST
    INDEXTTS_PORT = $env:INDEXTTS_PORT
    INDEXTTS_APP_CONFIG = $env:INDEXTTS_APP_CONFIG
    NO_PROXY = $env:NO_PROXY
}

try {
    Write-Host "=== IndexTTS Main-Flow Verification ==="
    Write-Host "Isolated Port   : $Port"
    Write-Host "Isolated Config : $isolatedCfg"

    $env:PYTHONUTF8 = "1"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:GRADIO_ANALYTICS_ENABLED = "False"
    $env:GRADIO_TEMP_DIR = $gradioTmp
    $env:INDEXTTS_HOST = "127.0.0.1"
    $env:INDEXTTS_PORT = "$Port"
    $env:INDEXTTS_APP_CONFIG = $isolatedCfg
    $env:NO_PROXY = "127.0.0.1,localhost,::1"
    $env:no_proxy = "127.0.0.1,localhost,::1"

    # Step 1: CLI --help dry-run (hard timeout 15s)
    $cliProc = Start-Process -FilePath $pythonExe -ArgumentList @("-B", $cliScript, "--help") `
        -WorkingDirectory $runtimeDir -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $tmpRoot "cli_out.log") `
        -RedirectStandardError (Join-Path $tmpRoot "cli_err.log")
    $null = $cliProc.Handle
    if (-not $cliProc.WaitForExit(15000)) {
        & taskkill /PID $cliProc.Id /T /F 2>&1 | Out-Null
        throw "CLI --help timed out after 15s"
    }
    $cliProc.WaitForExit()
    if ($cliProc.ExitCode -ne 0) {
        $cliErr = Get-Content (Join-Path $tmpRoot "cli_err.log") -Raw -ErrorAction SilentlyContinue
        throw "CLI --help failed (exit=$($cliProc.ExitCode)): $cliErr"
    }
    $cliOut = Get-Content (Join-Path $tmpRoot "cli_out.log") -Raw -ErrorAction SilentlyContinue
    if ($cliOut -notmatch "IndexTTS Command Line") {
        throw "CLI --help output unexpected"
    }
    $cliOk = $true
    Write-Host "[OK]   CLI dry-run : indextts/cli.py --help (exit=0)"

    # Step 2: Launch webui.py in isolated background process
    $proc = Start-Process -FilePath $pythonExe -ArgumentList @("-B", $webuiScript) `
        -WorkingDirectory $runtimeDir -NoNewWindow -PassThru `
        -RedirectStandardOutput $stdoutLog `
        -RedirectStandardError $stderrLog
    $null = $proc.Handle
    Write-Host "[INFO] WebUI PID   : $($proc.Id) (waiting up to ${TimeoutSec}s for http://127.0.0.1:${Port}/)"

    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $baseUrl = "http://127.0.0.1:$Port"

    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) {
            $errText = Get-Content $stderrLog -Raw -ErrorAction SilentlyContinue
            throw "WebUI exited prematurely (exit=$($proc.ExitCode)): $errText"
        }
        try {
            $resp = Invoke-WebRequest -Uri "$baseUrl/" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
            $httpStatus = [int]$resp.StatusCode
            if ($httpStatus -eq 200) {
                $cfgResp = Invoke-WebRequest -Uri "$baseUrl/config" -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
                $configStatus = [int]$cfgResp.StatusCode
                if ($configStatus -eq 200 -and $cfgResp.Content -match '"components"') {
                    $webuiOk = $true
                    break
                }
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }

    if (-not $webuiOk) {
        $errTail = Get-Content $stderrLog -Tail 20 -ErrorAction SilentlyContinue | Out-String
        throw "WebUI health probe timed out after ${TimeoutSec}s (last HTTP=$httpStatus). Stderr tail: $errTail"
    }

    Write-Host "[OK]   WebUI Probe : GET / -> HTTP $httpStatus, GET /config -> HTTP $configStatus (Gradio components verified)"
} catch {
    $failReason = $_.Exception.Message
    Write-Host "[FAIL] Verify      : $failReason"
} finally {
    # Always kill process tree
    if ($null -ne $proc) {
        try {
            if (-not $proc.HasExited) {
                & taskkill /PID $proc.Id /T /F 2>&1 | Out-Null
                $proc.WaitForExit(5000) | Out-Null
            }
        } catch {}
    }

    # Restore environment variables
    foreach ($k in $envBackup.Keys) {
        if ($null -eq $envBackup[$k]) {
            Remove-Item "Env:$k" -ErrorAction SilentlyContinue
        } else {
            Set-Item "Env:$k" -Value $envBackup[$k]
        }
    }

    # Cleanup isolated temp directory
    if (Test-Path $tmpRoot) {
        Remove-Item -Path $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Verify no residual port listener and no git status pollution
Start-Sleep -Milliseconds 300
$leftoverConn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
$portClean = ($null -eq $leftoverConn)

Push-Location $repoRoot
$gitAfter = (& git status --porcelain 2>&1) | Out-String
Pop-Location
$gitClean = ($gitBefore -eq $gitAfter)

$sw.Stop()
$elapsed = [math]::Round($sw.Elapsed.TotalSeconds, 2)

Write-Host "[INFO] Port Clean  : $portClean (port $Port released)"
Write-Host "[INFO] Git Clean   : $gitClean (no new git status pollution)"
Write-Host "ELAPSED_SEC=$elapsed"

if ($cliOk -and $webuiOk -and $portClean -and $gitClean) {
    Write-Host "STATUS=PASS"
    exit 0
} else {
    Write-Host "STATUS=FAIL"
    exit 1
}
