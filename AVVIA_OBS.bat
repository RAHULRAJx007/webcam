@echo off
call "%~dp0AVVIA.bat" --no-virtual-camera %*
exit /b %errorlevel%
