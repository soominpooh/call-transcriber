@echo off
REM Build CallTranscriber.exe (needs Python 3.12 from python.org)
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python launcher "py" not found. Install Python 3.12 from https://www.python.org/downloads/
  pause
  exit /b 1
)

if not exist .venv (
  echo Creating virtual environment...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo [ERROR] Python 3.12 not found. Install Python 3.12 64-bit and try again.
    pause
    exit /b 1
  )
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller==6.22.3
if errorlevel 1 goto :fail

pyinstaller --noconfirm CallTranscriber.spec
if errorlevel 1 goto :fail

echo.
echo ============================================================
echo  DONE:  dist\CallTranscriber\CallTranscriber.exe
echo  Copy the whole dist\CallTranscriber folder to use it anywhere.
echo ============================================================
pause
exit /b 0

:fail
echo [ERROR] Build failed. See messages above.
pause
exit /b 1
