@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Upload to UNO Q and turn on autostart (for the live demo: board starts the fretboard by itself on boot).
rem Needs SSH key login. Default address is the USB link (192.168.7.2); pass arduino@<wifi-ip> to use Wi-Fi. Log: unoq_venue_log.txt
set "BOARD=arduino@192.168.7.2"
if not "%~1"=="" set "BOARD=%~1"
set "LOG=%~dp0unoq_venue_log.txt"
set "SSHO=-o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new"
echo ==== %date% %time%  %BOARD% > "%LOG%"
tar -cf - tuner.py position.py notegate.py knockfilter.py detector.py rhythm.py calib.py recorder.py fretboard.py micsource.py unoq_test.py static board | ssh %SSHO% %BOARD% "mkdir -p ~/guitar && tar -xf - -C ~/guitar && cd ~/guitar && sh board/autostart.sh on && sleep 10 && sh board/autostart.sh status" >> "%LOG%" 2>&1
echo exit=%errorlevel% >> "%LOG%"
echo DONE >> "%LOG%"
