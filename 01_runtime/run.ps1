param(
    [ValidateSet("main", "tts")]
    [string]$Mode = "main",
    [switch]$Background,
    [switch]$OpenBrowser,
    [switch]$Stop,
    [int]$Port = 0,
    [int]$TimeoutSec = 45
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
try { chcp 65001 | Out-Null } catch {}

if ($Port -le 0) {
    if ($env:INDEXTTS_PORT -and ($env:INDEXTTS_PORT -match '^\d+$')) {
        $Port = [int]$env:INDEXTTS_PORT
    } else {
        $Port = if ($Mode -eq "tts") { 9872 } else { 9874 }
    }
}

$env:PYTHONUTF8 = "1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:INDEXTTS_HOST = "127.0.0.1"
$env:INDEXTTS_PORT = "$Port"
$env:NO_PROXY = "127.0.0.1,localhost,::1"
$env:no_proxy = $env:NO_PROXY

$workspaceRoot = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $workspaceRoot "02_data_and_artifacts\data\logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$pidFile = Join-Path $logDir "indextts_${Mode}_${Port}.pid"
$stdoutLog = Join-Path $logDir "indextts_${Mode}_${Port}.out.log"
$stderrLog = Join-Path $logDir "indextts_${Mode}_${Port}.err.log"
$url = "http://127.0.0.1:$Port/"

function Test-HttpReady([string]$TargetUrl) {
    try {
        $req = [System.Net.WebRequest]::Create($TargetUrl)
        $req.Timeout = 2000
        $req.Proxy = $null
        $resp = $req.GetResponse()
        $code = [int]$resp.StatusCode
        $resp.Close()
        return ($code -ge 200 -and $code -lt 400)
    } catch {
        return $false
    }
}

function Get-ListeningPids([int]$TargetPort) {
    $pids = @()
    try {
        $conns = Get-NetTCPConnection -LocalPort $TargetPort -State Listen -ErrorAction SilentlyContinue
        if ($conns) {
            $pids = @($conns | Select-Object -ExpandProperty OwningProcess -Unique)
        }
    } catch {}
    return $pids
}

function Stop-ServiceProcessTree([int]$TargetPid) {
    if ($TargetPid -le 0) { return }
    try {
        $p = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
        if ($p) {
            & taskkill /PID $TargetPid /T /F 2>&1 | Out-Null
        }
    } catch {}
}

if ($Stop) {
    $stoppedAny = $false
    if (Test-Path $pidFile) {
        $rawPid = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($rawPid -and ($rawPid.Trim() -match '^\d+$')) {
            Stop-ServiceProcessTree ([int]$rawPid.Trim())
            $stoppedAny = $true
        }
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    }
    foreach ($lpid in (Get-ListeningPids $Port)) {
        Stop-ServiceProcessTree $lpid
        $stoppedAny = $true
    }
    if ($stoppedAny) {
        Write-Host "[OK] Stopped IndexTTS ($Mode) on port $Port." -ForegroundColor Green
    } else {
        Write-Host "[INFO] IndexTTS ($Mode) on port $Port is not running." -ForegroundColor Yellow
    }
    exit 0
}

$python = Join-Path $PSScriptRoot "python.exe"
if (-not (Test-Path $python)) {
    throw "python.exe not found in $PSScriptRoot"
}

$entry = if ($Mode -eq "tts") { "webui.py" } else { "app.py" }

if ($Background) {
    if (Test-HttpReady $url) {
        $existingPids = Get-ListeningPids $Port
        Write-Host "[INFO] IndexTTS ($Mode) is already running at $url (PID: $($existingPids -join ','))." -ForegroundColor Cyan
        if ($OpenBrowser) {
            Start-Process $url | Out-Null
            Write-Host "[OK] Opened $url in default browser." -ForegroundColor Green
        }
        exit 0
    }

    Write-Host "Starting IndexTTS ($Mode) in background..." -ForegroundColor Green
    Write-Host "Entry  : $entry" -ForegroundColor Cyan
    Write-Host "URL    : $url" -ForegroundColor Cyan
    Write-Host "Logs   : $stdoutLog" -ForegroundColor DarkGray

    $proc = Start-Process `
        -FilePath $python `
        -ArgumentList @("-B", $entry) `
        -WorkingDirectory $PSScriptRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdoutLog `
        -RedirectStandardError $stderrLog `
        -PassThru

    Set-Content -Path $pidFile -Value "$($proc.Id)" -Encoding ASCII

    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) {
            Write-Host "[ERROR] IndexTTS exited prematurely (exit=$($proc.ExitCode)). Check log: $stderrLog" -ForegroundColor Red
            if (Test-Path $stderrLog) {
                Get-Content $stderrLog -Tail 20 | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
            }
            Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
            exit 1
        }
        if (Test-HttpReady $url) {
            $ready = $true
            break
        }
        Start-Sleep -Milliseconds 500
    }

    if (-not $ready) {
        Write-Host "[ERROR] Timed out waiting ${TimeoutSec}s for $url (PID=$($proc.Id)). Check log: $stderrLog" -ForegroundColor Red
        exit 1
    }

    Write-Host "[OK] IndexTTS ($Mode) is ready in background (PID=$($proc.Id)) -> $url" -ForegroundColor Green
    if ($OpenBrowser) {
        Start-Process $url | Out-Null
        Write-Host "[OK] Opened $url in default browser." -ForegroundColor Green
    }
    exit 0
}

Write-Host "Starting IndexTTS ($Mode)..." -ForegroundColor Green
Write-Host "Entry: $entry" -ForegroundColor Cyan
Write-Host "Host: 127.0.0.1:$Port" -ForegroundColor Cyan
& $python $entry
