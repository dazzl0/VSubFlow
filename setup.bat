@echo off
setlocal
cd /d "%~dp0."

echo ============================================================
echo   VSubFlow Windows One-Click Setup
echo ============================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ was not found in PATH.
    echo Please install Python 3.11 or 3.12 from https://www.python.org/downloads/
    echo and make sure "Add python.exe to PATH" is checked.
    pause
    exit /b 1
)

for /f "delims=" %%V in ('python --version 2^>^&1') do echo [1/5] Detected %%V

if not exist "data\_tmp" mkdir "data\_tmp"
set "TMP=%CD%\data\_tmp"
set "TEMP=%CD%\data\_tmp"
set "TMPDIR=%CD%\data\_tmp"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if not exist ".venv\Scripts\python.exe" (
    echo [2/5] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo [2/5] Reusing existing .venv virtual environment.
)

set "VENV_PY=%CD%\.venv\Scripts\python.exe"

echo [3/5] Installing core dependencies from requirements.txt ...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
    echo [WARN] pip upgrade failed; continuing with existing pip.
)
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

echo.
choice /C YN /M "[4/5] Install optional NVIDIA GPU CUDA 12 runtime packages (nvidia-cublas-cu12, nvidia-cudnn-cu12)"
if errorlevel 2 (
    echo Skipping optional CUDA packages ^(CPU mode will be used unless CUDA 12 is already installed^).
) else (
    echo Installing NVIDIA CUDA 12 runtime packages ...
    "%VENV_PY%" -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
    if errorlevel 1 (
        echo [WARN] CUDA package installation failed; VSubFlow will fall back to CPU mode.
    )
)

echo.
echo [5/5] Verifying core imports ...
"%VENV_PY%" -c "import PySide6, faster_whisper, httpx, yt_dlp; print('Core imports OK (PySide6, faster_whisper, httpx, yt_dlp)')"
if errorlevel 1 (
    echo [ERROR] Import verification failed. Please check the output above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Setup complete!
echo   To start VSubFlow:
echo     - Double-click the VSubFlow .bat launcher in this folder
echo     - Or run: .venv\Scripts\pythonw.exe run.py
echo   Tip: Install FFmpeg via: winget install Gyan.FFmpeg
echo ============================================================
pause
exit /b 0
