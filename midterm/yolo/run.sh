#!/bin/sh
# 在 UNO Q 上啟動即時辨識。用 App Lab 內建的 python-apps-base 映像檔執行（裡面已有 OpenCV），不用另外安裝套件。
#
#   sh run.sh                      # 預設：人臉偵測
#   sh run.sh yolo-x-nano          # 換成 YOLOX-Nano（80 類物件）
#   sh run.sh my-model.eim         # 換成自己的權重（放在 models/ 資料夾）
#   sh run.sh stop                 # 停止
set -e
cd "$(dirname "$0")"
DIR="$(pwd)"
NAME=unoq-yolo
IMAGE="${IMAGE:-ghcr.io/arduino/app-bricks/python-apps-base:0.13.2}"
SOURCE="${SOURCE:-rtsp://127.0.0.1:8554/phone}"

if [ "$1" = "stop" ]; then
  docker rm -f "$NAME" >/dev/null 2>&1 && echo "已停止" || echo "沒有在執行"
  exit 0
fi

MODEL="${1:-lw-face-det}"
case "$MODEL" in *.eim) ;; *) MODEL="$MODEL.eim" ;; esac
if [ ! -f "models/$MODEL" ]; then
  echo "找不到 models/$MODEL。可以先執行 sh get_builtin_models.sh 取出內建模型。"
  exit 1
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --network host \
  -v "$DIR":/app -w /app --entrypoint python3 "$IMAGE" \
  -u detect_stream.py --model "models/$MODEL" --source "$SOURCE" ${THRESHOLD:+--threshold $THRESHOLD} >/dev/null

IP=$(ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | cut -d/ -f1)
echo "辨識已啟動：$MODEL"
echo "  觀看： http://${IP}:8090/"
echo "  紀錄： docker logs -f $NAME"
