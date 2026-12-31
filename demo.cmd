@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo See demo\README.md to create the Python environment.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m demo --open
if errorlevel 1 pause
