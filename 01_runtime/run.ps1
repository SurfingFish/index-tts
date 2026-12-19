param(
    [ValidateSet("main", "tts")]
    [string]$Mode = "main"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null

$env:PYTHONUTF8 = "1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
$env:INDEXTTS_HOST = "127.0.0.1"
$env:NO_PROXY = "127.0.0.1,localhost,::1"
$env:no_proxy = $env:NO_PROXY

$python = Join-Path $PSScriptRoot "python.exe"
if (-not (Test-Path $python)) {
    throw "python.exe not found in $PSScriptRoot"
}

$entry = if ($Mode -eq "tts") { "webui.py" } else { "app.py" }

Write-Host "Starting IndexTTS ($Mode)..." -ForegroundColor Green
Write-Host "Entry: $entry" -ForegroundColor Cyan
Write-Host "Host: 127.0.0.1" -ForegroundColor Cyan

& $python $entry
