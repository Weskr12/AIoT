# UNO Q 聽音寫譜（第 1 階段：吉他調音器）

期末專題的目標，是讓 **Arduino UNO Q** 聽吉他彈出的單音旋律，抓出每一顆音，最後寫成譜。
第一步先做最小完整版本：**標準調弦調音器**。它和之後的「抓音符」用的是同一個音高偵測核心。

```mermaid
flowchart LR
    M["麥克風 / 音效卡"] --> Y["YIN 音高偵測<br/>每幀算出 f0"]
    Y --> S["中位數平滑"]
    S --> T["找最近的弦<br/>算偏差 cents"]
    T --> O["終端機指針顯示"]
```

## 目前功能

- 標準調弦 E2 A2 D3 G3 B3 E4（低音弦 → 高音弦），自動判斷最近的弦，也可以用 `--string` 鎖定某一條弦
- 顯示頻率、偏差（cents）和要轉緊或轉鬆
- 可以用即時麥克風、WAV 檔或內建合成音測試
- 純 Python＋numpy，YIN 自己實作，不依賴 aubio，在 UNO Q（aarch64）上也好裝

```
 A2   110.02 Hz  [----------●----------]   +0.3 cents  ✓ 準
 E2    81.48 Hz  [------●---|----------]  -19.7 cents  ↑ 太低，轉緊
```

## 使用方式

### Windows（快速測試）

雙擊 `run_tuner.bat`。它會依序安裝套件、跑自我測試、列出音訊裝置，按任意鍵後開始即時調音。

### 一般用法（電腦或 UNO Q）

```bash
pip install -r requirements.txt     # UNO Q 上還需要 sudo apt install libportaudio2
python3 tuner.py --selftest         # 合成撥弦音自我測試，不需要麥克風
python3 tuner.py --list-devices     # 列出音訊裝置
python3 tuner.py --device 1         # 指定裝置即時調音
python3 tuner.py --string A2        # 只調 A 弦
python3 tuner.py --wav test.wav     # 用 16-bit PCM WAV 測試
```

UNO Q 本身沒有麥克風，需要透過有外接供電的 USB-C hub 接 USB 麥克風或 USB 音效卡。

## 演算法重點

| 設計 | 原因 |
|---|---|
| YIN（累積平均正規化差分） | 對吉他這種泛音很強的聲音，比 FFT 找峰值更不容易抓成高八度 |
| 只在 70–400 Hz 找音高 | 空弦都在這個範圍；範圍限制住，就不會跑去抓高八度的泛音 |
| 拋物線插值 | 44.1 kHz 下 E4 一個週期約 134 樣本，差 1 個樣本就偏約 13 cents，插值後可到 1 cent 以下 |
| 最近 5 次結果取中位數 | 指針穩定，撥弦瞬間的怪值會被濾掉 |
| 音量門檻 | 靜音時不輸出，避免雜訊亂跳 |

## 測試結果

`--selftest` 用加法合成的撥弦音（基頻＋15 個泛音，刻意讓 2 倍頻比基頻強）測試六條空弦，每條各測準音、偏低 20 cents、偏高 15 cents：

- 最大誤差 **< 1 cent**，沒有八度錯誤
- 每幀運算約 0.6 ms（x86 雲端 CPU）；UNO Q 的 Cortex-A53 慢數倍仍足以即時處理

## 之後的規劃

1. **LED 矩陣顯示**：改成 App Lab 架構，Python 端算音高，透過 Bridge 傳給 MCU 顯示弦名與偏差
2. **抓音符**：`FMAX` 拉高到約 1400 Hz（涵蓋 24 格），從「6 條空弦」改成「12 個半音」，加上 onset 偵測切音
3. **寫成譜**：節拍器輔助的節奏量化 → music21 輸出 MusicXML → 瀏覽器端顯示
4. **（加分）TAB 譜**：用動態規劃找左手移動最少的把位

## 檔案

| 檔案 | 說明 |
|---|---|
| `tuner.py` | 調音器本體（YIN、調音邏輯、即時 / WAV / 自我測試三種模式） |
| `run_tuner.bat` | Windows 一鍵執行 |
| `requirements.txt` | Python 套件 |
