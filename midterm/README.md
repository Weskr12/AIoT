# UNO Q 手機相機串流

把 Android 手機的相機畫面，透過 Wi-Fi 經由 **Arduino UNO Q** 即時轉送到電腦。
手機只要用 Chrome 開一個網頁，不用裝 App；電腦可以用瀏覽器看，也可以用 Python/OpenCV 接進來做影像處理。

```mermaid
flowchart LR
    P["Android 手機<br/>Chrome 推流頁"] -- "WebRTC (WHIP)<br/>Wi-Fi" --> Q["Arduino UNO Q<br/>MediaMTX 串流伺服器"]
    Q -- "WebRTC (WHEP)" --> B["電腦瀏覽器<br/>觀看頁"]
    Q -- "RTSP" --> C["電腦 Python<br/>OpenCV 觀看器"]
    D["電腦"] -. "SSH 下指令 / ADB over USB 備援" .-> Q
```

## 為什麼經過 UNO Q

- **集中轉送**：手機只需要推一路影像給板子，板子可以同時轉給多台電腦或程式。
- **協定轉換**：手機送 WebRTC，板子同時提供 WebRTC（瀏覽器低延遲觀看）與 RTSP（給 OpenCV、VLC）。
- **邊緣運算的位置**：UNO Q 跑 Debian Linux，之後可以直接在板子上接這路影像做辨識，或用板上的 MCU 控制硬體。

## 硬體與軟體

| 項目 | 說明 |
|---|---|
| 板子 | Arduino UNO Q（Debian 13, aarch64, 4 GB RAM） |
| 串流伺服器 | [MediaMTX](https://github.com/bluenviron/mediamtx) v1.21.4（開源，單一執行檔） |
| 手機 | Android + Chrome（需要 HTTPS 才能開相機，所以伺服器使用自簽憑證） |
| 電腦 | 任何瀏覽器；或 Python 3 + OpenCV |

## 專案結構

```
board/setup.sh            在板子上下載 MediaMTX、核對 SHA256、產生自簽憑證、套用設定
board/start.sh            啟動伺服器並印出推流 / 觀看網址
board/stop.sh             停止伺服器
pc/rtsp_viewer.py         電腦端 OpenCV 觀看器（顯示解析度與 FPS，可截圖）
tests/e2e_fake_camera.mjs 端對端自動測試：假相機推流 → UNO Q → 觀看端
yolo/                     在 UNO Q 上即時辨識（人臉、YOLOX），換 .eim 權重就能辨識不同東西
```

板上辨識的用法和換權重的方法見 [yolo/README.md](yolo/README.md)。

## 安裝步驟

### 1. 板子端（UNO Q）

板子要先連上 Wi-Fi。用 SSH 或 `adb shell` 進到板子後：

```bash
git clone https://github.com/Weskr12/AIoT.git && cd AIoT/midterm/board
sh setup.sh
~/stream/start.sh
```

`start.sh` 會印出三個網址，例如：

```
手機推流： https://192.168.0.7:8889/phone/publish
電腦觀看： https://192.168.0.7:8889/phone
RTSP   ：  rtsp://192.168.0.7:8554/phone
```

### 2. 手機端

1. 手機連到和板子同一個 Wi-Fi。
2. 用 Chrome 開「手機推流」網址。第一次會出現憑證警告（自簽憑證），按「進階」→「繼續前往」。
3. 允許相機權限，`video device` 選後鏡頭，`video codec` 選 **H264**，解析度建議 1280×720，按 **publish**。

### 3. 電腦端

- 瀏覽器：開「電腦觀看」網址（同樣略過憑證警告）。
- Python：

  ```bash
  cd pc
  pip install -r requirements.txt
  python rtsp_viewer.py --host 192.168.0.7 --path phone
  ```

  視窗左上角顯示解析度與 FPS，按 `s` 截圖、`q` 離開。

## 測試

不用手機也能驗證整條路徑：在電腦上執行

```bash
node tests/e2e_fake_camera.mjs
```

它會開一個無頭瀏覽器，用假相機推流到 UNO Q，再開第二個分頁從 UNO Q 觀看，檢查觀看端真的有畫面在播放。

實測結果（電腦與 UNO Q 在同一個 Wi-Fi）：

| 測試 | 結果 |
|---|---|
| WebRTC 推流 → UNO Q → WebRTC 觀看 | 1920×1080，畫面持續播放，通過 |
| WebRTC 推流 → UNO Q → RTSP（OpenCV） | 1920×1080，約 23 fps（含連線時間） |

## 設定說明

`setup.sh` 只改 MediaMTX 預設設定檔中的這幾項，原始檔保留為 `mediamtx.yml.orig`：

| 設定 | 改成 | 原因 |
|---|---|---|
| `webrtcEncryption` | `true` | 手機瀏覽器只允許在 HTTPS 頁面開相機 |
| `rtmp` / `hls` / `srt` / `moq` | `false` | 用不到的協定關掉，少開連接埠 |
| `webrtcIPsFromInterfacesList` | `[wlan0, usb0]` | 只把 Wi-Fi 和 USB 網路的 IP 給瀏覽器 |
| `webrtcIPsFromInterfacesExcludeList` | `[docker0]` | 排除 Docker 虛擬網卡 |

使用的連接埠：`8889/tcp`（HTTPS 網頁與 WebRTC 握手）、`8189/udp`（WebRTC 影像）、`8554/tcp`（RTSP）。

## 安全性

- 私鑰與憑證（`server.key`、`server.crt`）在板子上由 `setup.sh` 產生，**不進版控**（見 `.gitignore`）。
- Repo 內沒有任何密碼或金鑰。連板子建議用 SSH 金鑰登入，不要把密碼寫進程式。
- 目前伺服器沒有設帳號密碼，任何同一個區網的人都能推流或觀看，只適合在自己的網路使用。

## 已知限制與後續

- Android 的 Chrome 不支援分享整個螢幕，所以「手機螢幕」串流要另外走 USB + ADB（例如 scrcpy）。
- 伺服器目前要手動執行 `start.sh`，還沒有設定開機自動啟動。
- 板子的 IP 由路由器 DHCP 分配，可能會變；`start.sh` 每次都會印出目前的網址。
