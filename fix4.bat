@echo off
title Final Fix Script

echo =========================================
echo   Fixing Library Dependency Versions...
echo =========================================
echo.

if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found.
    pause
    exit /b 1
)

call venv\Scripts\activate

echo Removing broken PyTorch and AI libraries...
pip uninstall -y torch torchvision torchaudio pyannote.audio faster-whisper >nul 2>&1

echo Re-installing CUDA PyTorch...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo Installing compatible AI libraries (pyannote.audio 3.1.1)...
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124

echo.
echo =========================================
echo   Fix complete! Please run run.bat again.
echo =========================================
pause
