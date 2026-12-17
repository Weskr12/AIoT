#!/bin/sh
# 在 Arduino UNO Q 上檢查環境並跑完整測試（不需要 sudo）。
# 用法：在 ~/guitar 裡執行  sh board/setup.sh
set -u
cd "$(dirname "$0")/.."
. board/common.sh

echo "[1/4] 找 Python 和 numpy"
if python3 -c "import numpy" 2>/dev/null; then
  RUNNER=host; echo "      用板子本身的 python3（$(python3 -c 'import numpy;print("numpy",numpy.__version__)')）"
elif command -v docker >/dev/null 2>&1 && { docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull -q "$IMAGE" >/dev/null; } \
     && docker run --rm --entrypoint python3 "$IMAGE" -c "import numpy" 2>/dev/null; then
  RUNNER=docker; echo "      用 App Lab 的 Docker 映像檔 $IMAGE（裡面已有 numpy）"
elif python3 -m pip install --user --break-system-packages -q numpy 2>/dev/null && python3 -c "import numpy" 2>/dev/null; then
  RUNNER=host; echo "      已用 pip 安裝 numpy 到使用者目錄"
else
  echo "      找不到 numpy，也沒辦法自動安裝。請執行：sudo apt install python3-numpy"; exit 1
fi
echo "RUNNER=$RUNNER" > board/runner.conf

echo "[2/4] 找麥克風"
MICWAV=""
if ! command -v arecord >/dev/null 2>&1; then
  echo "      沒有 arecord。請執行：sudo apt install alsa-utils"
else
  DEV="${MIC:-$(mic_device)}"
  if [ -z "$DEV" ]; then
    echo "      沒有錄音裝置：UNO Q 本身沒有麥克風，請插 USB 麥克風（或 USB 音效卡），再重跑這個腳本"
  else
    arecord -l | grep '^card'
    echo "      用 $DEV 錄 4 秒：現在撥幾下空弦！"
    if timeout 10 arecord -q -D "$DEV" -f S16_LE -r 44100 -c 1 -d 4 mic_test.wav; then MICWAV=mic_test.wav
    else echo "      錄音失敗（裝置被占用？可以用 MIC=plughw:卡,裝置 sh board/setup.sh 指定）"; fi
  fi
fi

echo "[3/4] 完整測試"
py unoq_test.py ${MICWAV:+--mic-wav $MICWAV}
CODE=$?

echo "[4/4] 完成（測試報告：~/guitar/unoq_test_report.txt）"
echo "      啟動：sh ~/guitar/board/run.sh       （沒有麥克風時可用 sh ~/guitar/board/run.sh --demo）"
echo "      然後在同一個 Wi-Fi 的電腦或手機打開 http://$(board_ip):${PORT:-8000}/"
exit $CODE
