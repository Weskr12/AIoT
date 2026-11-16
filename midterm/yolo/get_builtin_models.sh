#!/bin/sh
# 從 UNO Q 上 Arduino App Lab 內建的 ei-models-runner 映像檔，把原生附的模型複製到 models/。
# 模型本來就在板子上，這裡只是複製出來，不需要上網下載。
set -e
cd "$(dirname "$0")"
mkdir -p models
IMAGE=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep 'app-bricks/ei-models-runner' | head -1)
if [ -z "$IMAGE" ]; then
  echo "板子上找不到 ei-models-runner 映像檔（要先在 App Lab 跑過一次物件偵測範例）"
  exit 1
fi
C=$(docker create "$IMAGE")
for m in lw-face-det yolo-x-nano; do
  docker cp "$C:/models/ootb/ei/$m.eim" "models/$m.eim" && echo "已複製 $m.eim"
done
docker rm "$C" >/dev/null
chmod +x models/*.eim
