#!/usr/bin/env python3
"""
最簡化吉他調音器（標準調弦 E2 A2 D3 G3 B3 E4）
- 音高偵測：YIN 演算法（numpy 自己實作，不依賴 aubio）
- 用法：
    python3 tuner.py --list-devices        列出音訊裝置
    python3 tuner.py                       用預設麥克風即時調音
    python3 tuner.py --device 1            指定裝置編號
    python3 tuner.py --string A2           鎖定只調某一條弦
    python3 tuner.py --wav test.wav        用錄好的 WAV 檔測試（16-bit PCM）
    python3 tuner.py --selftest            用合成撥弦音自我測試（不需麥克風）
"""
from __future__ import annotations   # 讓 str | None 型別註記在 Python 3.7+ 也能用

import argparse
import sys
import wave
from collections import deque

import numpy as np

# ---------- 標準調弦 ----------
STRINGS = {  # 低音弦 → 高音弦
    "E2": 82.41, "A2": 110.00, "D3": 146.83,
    "G3": 196.00, "B3": 246.94, "E4": 329.63,
}

SR = 44100          # 取樣率
FRAME = 4096        # 每次分析的樣本數（約 93 ms，低音 E 也有 7 個週期以上）
HOP = 2048          # 每次前進的樣本數（約每秒更新 21 次）
FMIN, FMAX = 70.0, 400.0   # 只在吉他空弦附近找，降低八度錯誤
YIN_THRESHOLD = 0.15
RMS_GATE = 0.01     # 低於這個音量視為靜音


# ---------- YIN 音高偵測 ----------
def yin_pitch(frame: np.ndarray, sr: int = SR):
    """回傳 (頻率 Hz, 非週期性 0~1)；偵測不到回傳 (None, 1.0)"""
    x = frame.astype(np.float64)
    x -= x.mean()
    n = len(x)
    tau_min = int(sr / FMAX)
    tau_max = min(int(sr / FMIN), n // 2)
    w = n - tau_max                      # 積分視窗長度

    # 1. 差分函數 d(τ) = Σ_{j<w} (x[j] - x[j+τ])²
    #    展開 = Σx[j]² + Σx[j+τ]² - 2·Σx[j]x[j+τ]，最後一項用 FFT 互相關加速
    size = 1 << (2 * n - 1).bit_length()
    sq = np.concatenate(([0.0], np.cumsum(x * x)))
    taus_all = np.arange(tau_max + 1)
    energy0 = sq[w]                                  # Σ_{j<w} x[j]²
    energy_tau = sq[taus_all + w] - sq[taus_all]     # Σ_{j<w} x[j+τ]²
    fx = np.fft.rfft(x, size)
    fw = np.fft.rfft(x[:w], size)
    r = np.fft.irfft(np.conj(fw) * fx, size)[: tau_max + 1]
    d = energy0 + energy_tau - 2.0 * r

    # 2. 累積平均正規化差分 d'(τ)
    dprime = np.ones_like(d)
    cumsum = np.cumsum(d[1:])
    taus = np.arange(1, tau_max + 1)
    dprime[1:] = d[1:] * taus / np.maximum(cumsum, 1e-12)

    # 3. 絕對門檻：找第一個低於門檻的谷底
    tau = None
    for t in range(tau_min, tau_max):
        if dprime[t] < YIN_THRESHOLD:
            while t + 1 < tau_max and dprime[t + 1] < dprime[t]:
                t += 1
            tau = t
            break
    if tau is None:                      # 沒有低於門檻 → 取全域最小但標記為不可靠
        tau = tau_min + int(np.argmin(dprime[tau_min:tau_max]))
        if dprime[tau] > 0.35:
            return None, float(dprime[tau])

    # 4. 拋物線插值，取得小於一個樣本的精度
    if 1 <= tau < tau_max:
        a, b, c = dprime[tau - 1], dprime[tau], dprime[tau + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
    else:
        shift = 0.0
    return sr / (tau + shift), float(dprime[tau])


# ---------- 調音邏輯 ----------
def cents(f: float, ref: float) -> float:
    return 1200.0 * np.log2(f / ref)


def nearest_string(f: float, locked: str | None = None):
    if locked:
        return locked, STRINGS[locked]
    name = min(STRINGS, key=lambda k: abs(cents(f, STRINGS[k])))
    return name, STRINGS[name]


def render(f: float, locked: str | None) -> str:
    name, ref = nearest_string(f, locked)
    c = cents(f, ref)
    width = 21                          # 指針區寬度，每格 5 cents，範圍 ±50
    pos = int(round(np.clip(c, -50, 50) / 5)) + width // 2
    bar = ["-"] * width
    bar[width // 2] = "|"
    bar[pos] = "●"
    if abs(c) <= 3:
        status = "✓ 準"
    elif c < 0:
        status = "↑ 太低，轉緊"
    else:
        status = "↓ 太高，轉鬆"
    return f"{name:>3}  {f:7.2f} Hz  [{''.join(bar)}]  {c:+6.1f} cents  {status}"


class Tuner:
    def __init__(self, locked=None):
        self.locked = locked
        self.history = deque(maxlen=5)   # 最近 5 次結果取中位數，指針比較不會亂跳

    def process(self, frame: np.ndarray):
        if np.sqrt(np.mean(frame ** 2)) < RMS_GATE:
            self.history.clear()
            return None
        f, _ = yin_pitch(frame)
        if f is None:
            return None
        self.history.append(f)
        return float(np.median(self.history))


# ---------- 輸入來源 ----------
def run_live(device, locked):
    import sounddevice as sd            # 只有即時模式才需要
    tuner = Tuner(locked)
    buf = np.zeros(FRAME, dtype=np.float32)
    print("開始調音（Ctrl+C 結束）\n")
    with sd.InputStream(samplerate=SR, channels=1, blocksize=HOP,
                        device=device, dtype="float32") as stream:
        try:
            while True:
                block, _ = stream.read(HOP)
                buf = np.roll(buf, -HOP)
                buf[-HOP:] = block[:, 0]
                f = tuner.process(buf)
                line = render(f, locked) if f else "  …  等待撥弦"
                sys.stdout.write("\r" + line.ljust(78))
                sys.stdout.flush()
        except KeyboardInterrupt:
            print("\n結束")


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if sw != 2:
            sys.exit("只支援 16-bit PCM WAV")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    data = data.reshape(-1, ch).mean(axis=1) / 32768.0
    if sr != SR:                         # 簡單線性重取樣
        t_old = np.arange(len(data)) / sr
        t_new = np.arange(int(len(data) * SR / sr)) / SR
        data = np.interp(t_new, t_old, data)
    return data.astype(np.float32)


def run_wav(path, locked):
    data = read_wav(path)
    tuner = Tuner(locked)
    for i in range(0, len(data) - FRAME, HOP):
        f = tuner.process(data[i:i + FRAME])
        if f:
            print(f"{i / SR:6.2f}s  " + render(f, locked))


# ---------- 自我測試：加法合成撥弦音（頻率精確已知） ----------
def pluck(freq, dur=1.5, sr=SR, seed=0):
    """基頻＋15 個泛音，高泛音衰減較快；刻意讓 2 倍頻比基頻強，測八度錯誤"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    out = np.zeros_like(t)
    for k in range(1, 16):
        amp = 1.0 / k
        if k == 2:
            amp = 1.3                     # 2 倍頻比基頻還強（低音弦常見）
        decay = 1.5 + 0.8 * k             # 高泛音衰減得快
        out += amp * np.exp(-decay * t) * np.sin(2 * np.pi * k * freq * t
                                                 + rng.uniform(0, 2 * np.pi))
    out += 0.01 * rng.standard_normal(len(t))   # 一點雜訊
    return (out / np.max(np.abs(out)) * 0.5).astype(np.float32)


def selftest():
    print("用合成撥弦音測試（實際頻率 → 偵測結果）\n")
    worst = 0.0
    for name, ref in STRINGS.items():
        for detune in (-20, 0, +15):
            true_f = ref * 2 ** (detune / 1200)
            sig = pluck(true_f, seed=hash(name) % 1000)
            tuner = Tuner()
            est = None
            for i in range(int(0.1 * SR), int(0.8 * SR), HOP):   # 跳過起音
                r = tuner.process(sig[i:i + FRAME])
                est = r if r else est
            err = cents(est, true_f) if est else float("nan")
            worst = max(worst, abs(err))
            print(f"{name} {detune:+3d}c  真實 {true_f:7.2f} Hz → "
                  f"{render(est, None)}   (誤差 {err:+.1f} c)")
    print(f"\n最大誤差：{worst:.1f} cents")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="最簡化吉他調音器")
    ap.add_argument("--device", type=int, default=None, help="音訊輸入裝置編號")
    ap.add_argument("--string", choices=list(STRINGS), help="鎖定某一條弦")
    ap.add_argument("--wav", help="用 WAV 檔測試")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
    elif a.selftest:
        selftest()
    elif a.wav:
        run_wav(a.wav, a.string)
    else:
        run_live(a.device, a.string)
