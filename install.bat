@echo off
title Setup Script

echo =========================================
echo   Script Creator Tool - Setup
echo =========================================
echo.

:: Check python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10 or 3.11.
    pause
    exit /b 1
)

echo [1/3] Creating virtual environment (venv)...
if not exist venv (
    python -m venv venv
) else (
    echo venv already exists.
)

echo.
echo [2/3] Installing required libraries...
call venv\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip >nul

echo Installing PyTorch (CUDA 12.4) for RTX2060...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo Installing other dependencies (this may take a few minutes)...
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124

echo.
echo [3/3] Setting up browser engine for PDF generation...
playwright install chromium

echo.
echo =========================================
echo   Setup is complete!
echo   Please run run.bat to start the app.
echo =========================================
pause
