@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "NO_PROXY=localhost,127.0.0.1"
set "ANONYMIZED_TELEMETRY=False"
if not exist ".venv\Scripts\python.exe" (
    echo Create the Python environment first. See README.md.
    pause
    exit /b 1
)
if not exist "data\chroma\chroma.sqlite3" (
    echo Building the course index for the first time...
    ".venv\Scripts\python.exe" -m src.rebuild
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" -m src.launch
if errorlevel 1 pause
