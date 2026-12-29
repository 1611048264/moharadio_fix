@echo off
setlocal
cd /d "%~dp0"

set "PY_CMD="
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_CMD=%~dp0.venv\Scripts\python.exe"
) else (
    py -3.12 -V >nul 2>nul
    if not errorlevel 1 (
        set "PY_CMD=py -3.12"
    ) else (
        py -3 -V >nul 2>nul
        if not errorlevel 1 (
            set "PY_CMD=py -3"
        ) else (
            set "PY_CMD=python"
        )
    )
)

echo Using Python: %PY_CMD%
%PY_CMD% "%~dp0cli.py" webui --host 0.0.0.0 --port 7860 --open-browser %*
if errorlevel 1 pause
