@echo off
chcp 65001 > nul
echo =========================================
echo Starting setup for V2 Features
echo =========================================

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] venv not found. Please run setup.bat first to build the base environment!
    pause
    exit /b 1
)

call venv\Scripts\activate.bat

echo.
echo Installing additional packages for V2 (Demucs, python-dotenv, soundfile)...
pip install demucs python-dotenv soundfile

echo.
echo =========================================
echo V2 Setup completed successfully!
echo =========================================
pause
