@echo off
title Error Fix Script 3

echo =========================================
echo   Upgrading PyTorch to CUDA 12.4...
echo =========================================
echo.

if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found.
    pause
    exit /b 1
)

call venv\Scripts\activate

echo Upgrading PyTorch to cu124 to provide cublas64_12.dll for faster-whisper...
pip install torch torchvision torchaudio --force-reinstall --index-url https://download.pytorch.org/whl/cu124

echo Reinstalling other components to ensure no conflicts...
pip install pyannote.audio faster-whisper

echo.
echo =========================================
echo   Fix complete! Please run run.bat again.
echo =========================================
pause
