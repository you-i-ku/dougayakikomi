@echo off
title Error Fix Script 2

echo =========================================
echo   Fixing faster-whisper (CUDA 12) Error...
echo =========================================
echo.

if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found.
    pause
    exit /b 1
)

call venv\Scripts\activate

echo Downgrading and locking ctranslate2 and faster-whisper to CUDA 11 compatible versions...
pip install faster-whisper==0.10.1 ctranslate2==3.24.1

echo.
echo =========================================
echo   Fix complete! Please run run.bat again.
echo =========================================
pause
