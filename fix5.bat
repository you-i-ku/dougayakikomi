@echo off
title Final Numpy Fix Script

echo =========================================
echo   Fixing Numpy 2.0 Incompatibility...
echo =========================================
echo.

if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found.
    pause
    exit /b 1
)

call venv\Scripts\activate

echo Downgrading Numpy to version 1.x (compatible with pyannote.audio 3.1.1)...
pip install "numpy<2.0.0"

echo.
echo =========================================
echo   Fix complete! Please run run.bat again.
echo =========================================
pause
