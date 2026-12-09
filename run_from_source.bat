@echo off
REM Run from source without building an exe (after build.bat created .venv)
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" pythonw app.py
