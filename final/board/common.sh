# setup.sh 和 run.sh 共用：決定用哪個 Python、找麥克風、板子 IP
IMAGE="${IMAGE:-ghcr.io/arduino/app-bricks/python-apps-base:0.13.2}"   # App Lab 內建映像檔（已有 numpy）

py() {   # 用選好的 Python 執行（板子本身的 python3，或 App Lab 的 Docker 映像檔）
  if [ "${RUNNER:-host}" = docker ]; then
    docker run --rm -i --init --network host -u "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$PWD":/app -w /app --entrypoint python3 "$IMAGE" -u "$@"
  else
    python3 -u "$@"
  fi
}

mic_device() {   # 第一個能錄音的裝置 → plughw:卡,裝置（自動轉取樣率／聲道）
  arecord -l 2>/dev/null | sed -n 's/^card \([0-9]*\):.*device \([0-9]*\):.*/plughw:\1,\2/p' | head -1
}

board_ip() {   # Wi-Fi 的 IP；沒有 wlan0 就用第一個非 Docker 的 IP
  ip=$(ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
  [ -z "$ip" ] && ip=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -v '^172\.17\.' | grep '\.' | head -1)
  echo "${ip:-<板子的IP>}"
}
