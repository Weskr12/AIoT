#!/bin/sh
# 啟動（或重啟）MediaMTX，輸出寫到 ~/stream/mediamtx.log
cd "$HOME/stream" || exit 1
pkill -x mediamtx 2>/dev/null && sleep 1
nohup ./mediamtx mediamtx.yml > mediamtx.log 2>&1 &
sleep 2
if pgrep -x mediamtx >/dev/null; then
  IP=$(ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
  echo "MediaMTX 已啟動"
  echo "  手機推流： https://${IP}:8889/phone/publish"
  echo "  電腦觀看： https://${IP}:8889/phone"
  echo "  RTSP   ：  rtsp://${IP}:8554/phone"
else
  echo "啟動失敗，請看 ~/stream/mediamtx.log"
  exit 1
fi
