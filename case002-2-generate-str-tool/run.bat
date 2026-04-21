@echo off
setlocal

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found.
    echo Please run setup.bat first to initialize the environment.
    pause
    exit /b 1
)

echo Starting WhisperX SRT Generator...
call venv\Scripts\activate.bat
python generate_srt.py

echo.
echo Process finished.
pause
