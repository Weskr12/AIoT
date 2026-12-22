#!/bin/sh
# 在 UNO Q 上啟動指板顯示；同一個 Wi-Fi 的電腦／手機用瀏覽器打開板子的 IP:8000
#   sh board/run.sh              用麥克風（自動：優先 USB 麥克風，其次 UNO Q Audio；網頁上可以換）
#   sh board/run.sh --demo       不用麥克風，播放內建示範旋律
#   MIC=plughw:1,0 PORT=8080 sh board/run.sh   指定麥克風和連接埠
#   sh board/run.sh stop         停止（背景執行時用）
#   其他參數照樣傳給 fretboard.py，例如 --release normal
set -u
cd "$(dirname "$0")/.."
. board/common.sh
DOCKER_NAME=guitar-fretboard
stop_all() {
  docker rm -f "$DOCKER_NAME" >/dev/null 2>&1
  pkill -f "fretboard.py" 2>/dev/null
  pkill -f "arecord -q -D" 2>/dev/null
  return 0
}
if [ "${1:-}" = stop ]; then stop_all; echo "已停止"; exit 0; fi
stop_all                                   # 先停掉上一次的（避免連接埠被占用）
RUNNER=host; [ -f board/runner.conf ] && . board/runner.conf
PORT="${PORT:-8000}"
make_cert
echo "指板顯示：在同一個 Wi-Fi 的電腦或手機打開 http://$(board_ip):$PORT/   （Ctrl+C 結束）"
echo "要用打開網頁那台電腦的麥克風：改開 https://$(board_ip):8443/，在「麥克風」選單選「這台電腦：…」"

case "${1:-}" in
  --demo|--demo-rhythm|--wav) exec_src="";;
  *) exec_src=mic;;
esac

if [ -z "$exec_src" ]; then
  py fretboard.py --host 0.0.0.0 --port "$PORT" --no-browser "$@"
else
  # 板子本身的 python3 或 Docker 容器都直接用 arecord 讀音效裝置（網頁上可以換麥克風）
  py fretboard.py --host 0.0.0.0 --port "$PORT" --no-browser --alsa "${MIC:-auto}" "$@"
fi
