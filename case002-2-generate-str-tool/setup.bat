@echo off
setlocal
echo =========================================
echo Starting WhisperX Environment Setup
echo =========================================

echo.
echo [1/4] Creating virtual environment (venv)...
python -m venv venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create venv. Is Python installed?
    pause
    exit /b %errorlevel%
)

echo.
echo [2/4] Downloading and installing FFmpeg into venv...
powershell -Command "Write-Host 'Downloading FFmpeg (Shared Version for torchcodec)...'; Invoke-WebRequest -Uri 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-full-shared.zip' -OutFile 'ffmpeg.zip'; Write-Host 'Extracting...'; Expand-Archive -Path 'ffmpeg.zip' -DestinationPath . -Force; Move-Item -Path .\ffmpeg-*\bin\*.* -Destination .\venv\Scripts\ -Force; Remove-Item -Path 'ffmpeg.zip' -Force; Remove-Item -Path .\ffmpeg-* -Recurse -Force"

if not exist "venv\Scripts\ffmpeg.exe" (
    echo [ERROR] Failed to download or extract FFmpeg. Check your internet connection.
    pause
    exit /b 1
)

echo.
echo [3/4] Activating virtual environment and upgrading pip...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo [4/4] Installing necessary Python packages...

echo   Installing WhisperX (Latest version)...
pip install git+https://github.com/m-bain/whisperx.git

echo   Cleaning up overlapping PyPI PyTorch packages to prevent corruption...
pip uninstall -y torch torchvision torchaudio

echo   Installing CUDA 12.4 PyTorch (Red warnings here are REQUIRED and HARMLESS)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo.
echo =========================================
echo Setup completed successfully!
echo =========================================
echo [How to run]
echo 1. venv\Scripts\activate.bat
echo 2. python generate_srt.py
echo.
pause
