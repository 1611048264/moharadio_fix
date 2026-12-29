@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    py -3.12 "%~dp0cli.py" webui --host 0.0.0.0 --port 7860 --open-browser %*
) else (
    python "%~dp0cli.py" webui --host 0.0.0.0 --port 7860 --open-browser %*
)
if %ERRORLEVEL% NEQ 0 pause
