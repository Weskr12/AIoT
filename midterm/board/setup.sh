#!/bin/sh
# 在 Arduino UNO Q（Debian, aarch64）上安裝並設定 MediaMTX。
# 用法：在板子上執行  sh setup.sh
# 會建立 ~/stream，下載官方 release、核對 SHA256、產生自簽憑證、套用設定。
set -e

VERSION="${MEDIAMTX_VERSION:-v1.21.4}"
DIR="$HOME/stream"
FILE="mediamtx_${VERSION}_linux_arm64.tar.gz"
URL="https://github.com/bluenviron/mediamtx/releases/download/${VERSION}"

mkdir -p "$DIR"
cd "$DIR"

if [ ! -x ./mediamtx ]; then
  echo "[1/4] 下載 MediaMTX ${VERSION}"
  curl -fsSL -o "$FILE" "$URL/$FILE"
  curl -fsSL "$URL/checksums.sha256" | grep "linux_arm64" | sha256sum -c -
  tar xzf "$FILE"
  rm -f "$FILE"
  cp -n mediamtx.yml mediamtx.yml.orig
else
  echo "[1/4] MediaMTX 已存在，略過下載"
fi

# 收集板子目前的 IP，寫進憑證的 SAN，手機瀏覽器才接受這個 HTTPS 位址
echo "[2/4] 產生自簽 HTTPS 憑證"
SAN="DNS:$(hostname),DNS:$(hostname).local"
for ip in $(hostname -I); do
  case "$ip" in
    172.17.*|*:*) ;;               # 略過 docker0 與 IPv6
    *) SAN="$SAN,IP:$ip" ;;
  esac
done
if [ ! -f server.key ] || [ "$1" = "--renew-cert" ]; then
  openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 3650 \
    -keyout server.key -out server.crt -subj "/CN=$(hostname)" \
    -addext "subjectAltName=$SAN" 2>/dev/null
  chmod 600 server.key
fi
echo "      SAN = $SAN"

echo "[3/4] 套用設定"
sed -i \
  -e 's/^webrtcEncryption: false/webrtcEncryption: true/' \
  -e 's/^rtmp: true/rtmp: false/' \
  -e 's/^hls: true/hls: false/' \
  -e 's/^srt: true/srt: false/' \
  -e 's/^moq: true/moq: false/' \
  -e 's/^webrtcIPsFromInterfacesList: \[\]/webrtcIPsFromInterfacesList: [wlan0, usb0]/' \
  -e 's/^webrtcIPsFromInterfacesExcludeList: \[\]/webrtcIPsFromInterfacesExcludeList: [docker0]/' \
  mediamtx.yml

echo "[4/4] 複製啟動腳本"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cp "$SCRIPT_DIR/start.sh" "$SCRIPT_DIR/stop.sh" "$DIR/" 2>/dev/null || true
chmod +x "$DIR"/start.sh "$DIR"/stop.sh 2>/dev/null || true

echo "完成。執行 ~/stream/start.sh 啟動伺服器。"
