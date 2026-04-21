@echo off
title Starting Script Creator Tool...

echo =========================================
echo   Script Creator Tool - Runner
echo =========================================
echo.

if not exist venv (
    echo [ERROR] Virtual environment 'venv' not found.
    echo Please run install.bat first to set up the environment.
    pause
    exit /b 1
)

echo Activating virtual environment...
call venv\Scripts\activate

echo.
echo [Pre-check] Verifying required libraries...
python -c "import streamlit; print('  OK: streamlit', streamlit.__version__)" 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] streamlit is not installed. Run install.bat first.
    pause
    exit /b 1
)

python -c "import faster_whisper; print('  OK: faster-whisper')" 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] faster-whisper is not installed.
    echo Run: pip install faster-whisper
    pause
    exit /b 1
)

python -c "import numpy as np; np.NaN = np.nan if not hasattr(np, 'NaN') else np.NaN; import pyannote.audio; print('  OK: pyannote.audio')" 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] pyannote.audio is not installed.
    echo Run: pip install pyannote.audio==3.1.1
    pause
    exit /b 1
)

python -c "import imageio_ffmpeg; print('  OK: imageio-ffmpeg')" 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] imageio-ffmpeg is not installed.
    echo Run: pip install imageio-ffmpeg
    pause
    exit /b 1
)

python -c "import playwright; print('  OK: playwright')" 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] playwright is not installed.
    echo Run: pip install playwright ^&^& playwright install chromium
    pause
    exit /b 1
)

echo.
echo [Pre-check] All libraries OK!
echo.
echo Starting Streamlit app...
echo (If the app crashes, check the error messages above)
echo =========================================
echo.
streamlit run app.py --server.maxUploadSize 2000

echo.
echo =========================================
echo [INFO] Streamlit has exited.
echo If there was an error, check the messages above.
echo =========================================
pause
