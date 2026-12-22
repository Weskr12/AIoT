# setup.sh 和 run.sh 共用：決定用哪個 Python、找麥克風、板子 IP
IMAGE="${IMAGE:-ghcr.io/arduino/app-bricks/python-apps-base:0.13.2}"   # App Lab 內建映像檔（已有 numpy）

py() {   # 用選好的 Python 執行（板子本身的 python3，或 App Lab 的 Docker 映像檔）
  if [ "${RUNNER:-host}" = docker ]; then
    # 音效裝置用「掛載 /dev/snd ＋ cgroup 規則」而不是 --device：之後才插上的 USB 麥克風，容器裡也看得到
    docker run --rm -i --init --network host ${DOCKER_NAME:+--name $DOCKER_NAME} -u "$(id -u):$(id -g)" -e HOME=/tmp \
      -v /dev/snd:/dev/snd --device-cgroup-rule='c 116:* rmw' --group-add "$(audio_gid)" \
      -v "$PWD":/app -w /app --entrypoint python3 "$IMAGE" -u "$@"
  else
    python3 -u "$@"
  fi
}

audio_gid() {   # audio 群組的編號（容器裡要有這個群組才能開音效裝置）
  g=$(getent group audio | cut -d: -f3); echo "${g:-29}"
}

mic_device() {   # 找錄音裝置 → plughw:卡,裝置（plughw 自動轉取樣率／聲道）
  # 優先 USB 麥克風；其次 UAC2 Gadget（電腦把聲音經 USB 送進板子）；板子內建的 Imola 音效晶片沒有麥克風，不用
  list=$(arecord -l 2>/dev/null | grep '^card' | grep -vi 'imola')
  line=$(echo "$list" | grep -vi 'gadget' | head -1)
  [ -z "$line" ] && line=$(echo "$list" | head -1)
  echo "$line" | sed -n 's/^card \([0-9]*\):.*device \([0-9]*\):.*/plughw:\1,\2/p'
}

make_cert() {   # https 用的自簽憑證（瀏覽器只在 https 下才肯用麥克風）；容器裡不一定有 openssl，先在板子上做好
  [ -f .cert/cert.pem ] && [ -f .cert/key.pem ] && return 0
  command -v openssl >/dev/null 2>&1 || return 0
  mkdir -p .cert && openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 3650 -subj /CN=guitar-fretboard \
    -keyout .cert/key.pem -out .cert/cert.pem >/dev/null 2>&1
}

board_ip() {   # Wi-Fi 的 IP；沒有 wlan0 就用第一個非 Docker 的 IP
  ip=$(ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)
  [ -z "$ip" ] && ip=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -v '^172\.17\.' | grep '\.' | head -1)
  echo "${ip:-<板子的IP>}"
}
