#!/bin/sh
# UNO Q 開機自動啟動指板顯示（現場 Demo 用：只要插上 USB 線，不用 SSH）
#   sh board/autostart.sh on       開啟：現在啟動，之後每次開機自動啟動
#   sh board/autostart.sh off      關閉
#   sh board/autostart.sh status   看狀態和最近的紀錄
# 原理：Docker 開機就會啟動，容器設 --restart unless-stopped；容器裡的 arecord 直接讀板子的音效裝置
#       （優先 USB 麥克風，其次 UNO Q Audio＝電腦經 USB 播給板子的聲音）
set -u
cd "$(dirname "$0")/.."
. board/common.sh
NAME=guitar-fretboard
PORT="${PORT:-8000}"
case "${1:-status}" in
  on)
    docker rm -f "$NAME" >/dev/null 2>&1
    pkill -f "fretboard.py" 2>/dev/null
    AUDIO_GID=$(getent group audio | cut -d: -f3)
    docker run -d --name "$NAME" --restart unless-stopped --network host \
      --device /dev/snd --group-add "${AUDIO_GID:-29}" -u "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$PWD":/app -w /app --entrypoint python3 "$IMAGE" \
      -u fretboard.py --alsa "${MIC:-auto}" --host 0.0.0.0 --port "$PORT" --no-browser ${ARGS:-} >/dev/null \
      && echo "已開啟自動啟動：開機後約 30 秒就能打開 http://192.168.7.2:$PORT/（USB 線）或 http://$(board_ip):$PORT/（Wi-Fi）"
    ;;
  off)
    docker rm -f "$NAME" >/dev/null 2>&1; echo "已關閉自動啟動"
    ;;
  status)
    docker ps -a --filter name="$NAME" --format '{{.Names}}  {{.Status}}  restart={{.RunningFor}}'
    docker inspect -f 'restart policy: {{.HostConfig.RestartPolicy.Name}}' "$NAME" 2>/dev/null
    echo "--- 最近的紀錄"; docker logs --tail 8 "$NAME" 2>&1
    ;;
  *) echo "用法：sh board/autostart.sh on|off|status";;
esac
