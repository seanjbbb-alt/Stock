@echo off
REM QuantSignal launcher (Windows). Double-click to start; first run installs everything
REM into .venv (a few minutes), later runs start in seconds. Opens http://localhost:8501
setlocal
cd /d "%~dp0"

where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
  echo Python 3.10+ is required. Install it from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH" in the installer^) and run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First run: creating a private Python environment in .venv ...
  %PY% -m venv .venv || (pause & exit /b 1)
)
".venv\Scripts\python.exe" -c "import hashlib;print(hashlib.sha256(open('requirements.txt','rb').read()).hexdigest())" > .venv\.req_new
fc /b .venv\.req_new .venv\.requirements.sha >nul 2>nul
if errorlevel 1 (
  echo Installing dependencies ^(one time, a few minutes^) ...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install --no-deps -e . >nul
  copy /y .venv\.req_new .venv\.requirements.sha >nul
)
if not exist ".env" copy .env.example .env >nul

echo Starting QuantSignal ...
".venv\Scripts\python.exe" -m quantsignal.launch
pause
