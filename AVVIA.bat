@echo off
setlocal
cd /d "%~dp0"

set "VENV_DIR=.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_PY%" (
  echo [Webcam Suite] Creating local Python 3.12 environment...
  python -m uv venv --python 3.12 --python-preference only-managed "%VENV_DIR%" 2>nul
  if not exist "%VENV_PY%" (
    where py >nul 2>nul
    if not errorlevel 1 (
      py -3.12 -m venv "%VENV_DIR%" 2>nul
      if not exist "%VENV_PY%" py -3.13 -m venv "%VENV_DIR%" 2>nul
    )
  )
  if not exist "%VENV_PY%" python -m venv "%VENV_DIR%"
  if errorlevel 1 goto :error
)

"%VENV_PY%" -c "import cv2, mediapipe, numpy, pyvirtualcam, pygame, PIL" >nul 2>nul
if errorlevel 1 (
  echo [Webcam Suite] Installing required components. Internet is needed only this time...
  python -m uv pip install --python "%VENV_PY%" -r "requirements.txt" 2>nul
  if errorlevel 1 (
    "%VENV_PY%" -m pip install --upgrade pip
    if errorlevel 1 goto :error
    "%VENV_PY%" -m pip install -r "requirements.txt"
    if errorlevel 1 goto :error
  )
)

echo [Webcam Suite] Starting...
"%VENV_PY%" "app.py" %*
if errorlevel 1 goto :error
exit /b 0

:error
echo.
echo Could not start Webcam Suite.
pause
exit /b 1
