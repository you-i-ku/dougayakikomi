@echo off
title Error Fix Script

echo =========================================
echo   Fixing PyTorch Error...
echo =========================================
echo.

if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found.
    pause
    exit /b 1
)

call venv\Scripts\activate

echo Reinstalling correctly matched PyTorch packages for CUDA...
pip install torch torchvision torchaudio --force-reinstall --index-url https://download.pytorch.org/whl/cu118

echo.
echo =========================================
echo   Fix complete! Please run run.bat again.
echo =========================================
pause
