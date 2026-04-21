@echo off
title Ultimate Numpy Fix Script

echo =========================================
echo   Fixing Python 3.13 Incompatibilities...
echo =========================================
echo.

if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found.
    pause
    exit /b 1
)

call venv\Scripts\activate

echo Reverting to latest Numpy (Numpy 2.x) compatible with Python 3.13...
pip install numpy --upgrade

echo.
echo =========================================
echo   Fix complete! Please run run.bat again.
echo =========================================
pause
