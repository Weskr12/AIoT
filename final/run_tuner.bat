@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set "PY=python"
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
echo Python: %PY%
"%PY%" --version
echo.
echo [1/3] Installing numpy + sounddevice ...
"%PY%" -m pip install --quiet numpy sounddevice
echo.
echo [2/3] Self-test (synthetic plucks)
"%PY%" tuner.py --selftest
echo.
echo [3/3] Audio devices
"%PY%" tuner.py --list-devices
echo.
echo Press any key to start live tuning (Ctrl+C to stop) ...
pause >nul
"%PY%" tuner.py %*
pause
