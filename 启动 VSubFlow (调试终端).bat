@echo off
setlocal
cd /d "%~dp0."
if not exist "data\_tmp" mkdir "data\_tmp"
set "TMP=%CD%\data\_tmp"
set "TEMP=%CD%\data\_tmp"
set "TMPDIR=%CD%\data\_tmp"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
".venv\Scripts\python.exe" "run.py"
echo.
echo Exit code: %ERRORLEVEL%
pause
