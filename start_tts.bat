@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp001_runtime\run.ps1" -Mode tts -Background -OpenBrowser
if errorlevel 1 (
    echo.
    echo [ERROR] Startup failed. Press any key to close...
    pause >nul
    exit /b 1
)
exit /b 0
