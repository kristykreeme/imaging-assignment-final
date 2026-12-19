@echo off
cd /d "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Create the prototype environment using SETUP.md.
  pause
  exit /b 1
)
echo Opening the CT slice explorer. Press Ctrl+C here to stop it.
"%PYTHON%" -B app\app.py
if errorlevel 1 pause
