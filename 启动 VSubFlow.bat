@echo off
setlocal
cd /d "%~dp0."
if not exist "data\_tmp" mkdir "data\_tmp"
set "TMP=%CD%\data\_tmp"
set "TEMP=%CD%\data\_tmp"
set "TMPDIR=%CD%\data\_tmp"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist "%CD%\.venv\Scripts\pythonw.exe" (
    echo [ERROR] Missing "%CD%\.venv\Scripts\pythonw.exe"
    pause
    exit /b 1
)
start "" "%CD%\.venv\Scripts\pythonw.exe" "%CD%\run.py"
