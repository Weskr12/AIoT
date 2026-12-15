@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
"%PY%" -m pip install --quiet numpy sounddevice
echo Starting fretboard display (Ctrl+C to stop) ...
"%PY%" fretboard.py %*
pause
