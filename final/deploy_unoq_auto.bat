@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Non-interactive deploy to UNO Q (needs SSH key login, no password prompt).
rem Upload -> board/setup.sh (checks + full test) -> start in background. Log: unoq_deploy_log.txt
set "BOARD=arduino@192.168.0.7"
if not "%~1"=="" set "BOARD=%~1"
set "MODE=--demo"
if /i "%~2"=="mic" set "MODE="
set "LOG=%~dp0unoq_deploy_log.txt"
set "SSHO=-o BatchMode=yes -o ConnectTimeout=8"
echo ==== %date% %time%  %BOARD% > "%LOG%"
echo [1/2] upload + setup + tests >> "%LOG%"
tar -cf - tuner.py position.py notegate.py knockfilter.py detector.py rhythm.py calib.py recorder.py fretboard.py micsource.py unoq_test.py static board | ssh %SSHO% %BOARD% "mkdir -p ~/guitar && tar -xf - -C ~/guitar && cd ~/guitar && sh board/setup.sh" >> "%LOG%" 2>&1
echo setup_exit=%errorlevel% >> "%LOG%"
echo [2/2] start in background (%MODE%) >> "%LOG%"
ssh %SSHO% %BOARD% "cd ~/guitar && nohup sh board/run.sh %MODE% > run.log 2>&1 < /dev/null & sleep 8; cat ~/guitar/run.log; curl -s -o /dev/null -w 'http=%%{http_code}\n' http://127.0.0.1:8000/" >> "%LOG%" 2>&1
echo DONE >> "%LOG%"
