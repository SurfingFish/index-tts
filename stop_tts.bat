@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp001_runtime\run.ps1" -Mode tts -Stop
exit /b %errorlevel%
