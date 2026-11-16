# 在 UNO Q 上即時辨識（可替換權重）

`detect_stream.py` 在 UNO Q 上讀手機推上來的串流（RTSP），用模型做物件偵測，把畫好框的畫面用網頁送出來。
推論完全在板子上做，電腦只負責看結果。

```
手機 ──WebRTC──> MediaMTX ──RTSP──> detect_stream.py ──HTTP (MJPEG)──> 電腦瀏覽器
                  (UNO Q)             (UNO Q，模型推論)
```

## 使用

先照上一層 README 啟動串流、手機開始推流，然後在板子上：

```bash
cd midterm/yolo
sh get_builtin_models.sh     # 第一次：把板子原生附的模型複製到 models/
sh run.sh                    # 人臉偵測（預設）
sh run.sh yolo-x-nano        # 換成 YOLOX-Nano，可辨識 80 種物件
sh run.sh stop               # 停止
```

**手機推流時 video codec 一定要選 H264。** 推流頁預設是 AV1，瀏覽器看得到，但板子上的 OpenCV 沒有 AV1 解碼器，辨識程式會一直停在「等待串流」。

電腦瀏覽器開 `http://<板子IP>:8090/` 就能看到標註畫面，下方會顯示推論時間、FPS 和偵測到的東西。
`http://<板子IP>:8090/detections` 會回傳最新一張的偵測結果（JSON），方便其他程式使用。

## 換權重的方法

模型用的是 Edge Impulse 的 `.eim` 格式，也就是 Arduino App Lab 內建模型的格式。
程式啟動時會向模型詢問輸入大小、色彩通道、縮放方式和標籤，所以**換模型不用改任何程式**：

1. 把新的 `.eim` 檔放進 `models/`。
2. 執行 `sh run.sh <檔名>`。

`.eim` 的來源：

| 來源 | 做法 |
|---|---|
| 板子原生模型 | `sh get_builtin_models.sh`，目前取出 `lw-face-det`（人臉）和 `yolo-x-nano`（COCO 80 類） |
| 自己訓練 | 在 Edge Impulse Studio 訓練物件偵測模型（支援 YOLO 系列），Deployment 選 **Linux (AARCH64)** 下載 `.eim` |

可調參數（環境變數）：`THRESHOLD=0.3 sh run.sh`（信心門檻，預設 0.5）、`SOURCE=rtsp://...`（影像來源）。

## 實測速度（UNO Q，CPU 推論，輸入串流 1080p）

| 模型 | 輸入大小 | 類別數 | 每張時間 | 速度 |
|---|---|---|---|---|
| `lw-face-det.eim` 人臉偵測 | 320×256 灰階 | 1 | 約 108 ms | 約 8.3 fps |
| `yolo-x-nano.eim` YOLOX-Nano | 416×416 彩色 | 80 | 約 396 ms | 約 2.5 fps |

時間包含縮圖等前處理。程式只處理最新一張畫面，推論慢時會自動丟掉舊畫面，所以延遲不會越積越多。

## 檔案

| 檔案 | 說明 |
|---|---|
| `eim_model.py` | `.eim` 模型介面：啟動模型、讀取模型資訊、送影像、把框換算回原畫面座標 |
| `detect_stream.py` | 讀串流、推論、畫框、提供網頁與 JSON |
| `run.sh` | 用板子內建的 `python-apps-base` 映像檔（已含 OpenCV）啟動，不用另外裝套件 |
| `get_builtin_models.sh` | 從板子內建的 `ei-models-runner` 映像檔複製原生模型 |

模型檔（`.eim`）不放進 repo，因為它們是板子上既有的檔案，而且每個約 18 MB。
