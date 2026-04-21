@echo off
chcp 65001 > nul

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    pause
    exit /b 1
)

if not exist ".env" (
    echo HF_TOKEN=YOUR_TOKEN_HERE>.env
    echo [WARNING] .env file created. Please open it and set your HF_TOKEN!
)

call venv\Scripts\activate.bat
python generate_srt_v2.py
pause
