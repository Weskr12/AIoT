@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Upload the guitar fretboard system to Arduino UNO Q, then run all tests on the board.
set "BOARD=arduino@192.168.0.7"
set "IN="
set /p "IN=UNO Q user@IP (Enter = %BOARD%): "
if not "%IN%"=="" set "BOARD=%IN%"
where ssh >nul 2>nul || (echo ssh not found. Install "OpenSSH Client" in Windows Optional Features. & pause & exit /b 1)
where tar >nul 2>nul || (echo tar not found ^(needs Windows 10 1803 or later^). & pause & exit /b 1)

echo.
echo [1/2] Upload to %BOARD%:~/guitar and run tests (enter the board password once)
tar -cf - tuner.py position.py notegate.py knockfilter.py detector.py rhythm.py calib.py recorder.py fretboard.py micsource.py unoq_test.py static board | ssh %BOARD% "mkdir -p ~/guitar && tar -xf - -C ~/guitar && cd ~/guitar && sh board/setup.sh"
echo.
set "GO="
set /p "GO=[2/2] Start it on the board now? (Y = microphone / D = demo melody / N = no): "
if /i "%GO%"=="Y" ssh -t %BOARD% "sh ~/guitar/board/run.sh"
if /i "%GO%"=="D" ssh -t %BOARD% "sh ~/guitar/board/run.sh --demo"
pause
