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
FMIN, FMAX = 70.0, 1400.0  # 吉他全音域：E2（82 Hz）到 24 格 E6（1319 Hz）
FMAX_STRING = 400.0        # 調弦模式只需要空弦範圍，範圍小比較不會抓錯八度
MODE = "note"              # "note"＝顯示任何音；"string"＝標準調弦
YIN_THRESHOLD = 0.25   # YIN 門檻（越大越寬鬆，原本 0.15）
UNVOICED_MAX = 0.5     # 谷底高於這個值就當作不是音高（原本 0.35）
RMS_GATE = 0.001       # 音量門檻（原本 0.01；筆電麥克風收音小，要放寬）
HOLD_SEC = 2.0         # 偵測不到之後，畫面保留上一個結果的秒數
OCTAVE_RATIO = 0.3     # 兩倍週期的谷底深度 < 這個比例 × 目前谷底 → 改判低八度（原本 0.5：旁邊有空弦共振時會誤判成低八度）
OCTAVE_MIN_AP = 0.02   # 目前谷底已經很深（很乾淨）就不檢查，避免把真的高音改低
QUIET_SNR_DB = 2.0     # 聲音比環境雜訊底高不到這麼多 dB 時算「接近雜訊」…（比較 8/4/2 dB 後選 2 dB）
QUIET_AP = 0.03        # …接近雜訊時只接受非週期性很低（很乾淨）的結果，避免尾音被雜訊拉歪
                       # （原本是「音量小於 0.01 就要很乾淨」，筆電麥克風小聲時幾乎每個音都被擋掉）
FLOOR_PCT = 3          # 環境雜訊底＝最近幾秒音量的第幾百分位…
FLOOR_CAP = 0.003      # …但不超過 −50 dB（一直在彈、沒有空檔時，最小聲的部分其實是音樂，不是雜訊）
BAND_LO, BAND_HI = 50.0, 2500.0   # YIN 之前只保留這段頻率（吉他基頻最高約 1.3 kHz），雜訊少很多


# ---------- YIN 音高偵測 ----------
def bandlimit(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """頻域帶通：只留 BAND_LO ~ BAND_HI，邊緣用餘弦漸變（避免振鈴）。
    環境雜訊平均分布在 0–22 kHz，吉他基頻在 82–1319 Hz，濾掉之後訊雜比大約提高 10 dB"""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / sr)
    g = np.ones_like(f)
    lo_w, hi_w = 20.0, 500.0
    g[f < BAND_LO - lo_w] = 0
    m = (f >= BAND_LO - lo_w) & (f < BAND_LO)
    g[m] = 0.5 - 0.5 * np.cos(np.pi * (f[m] - (BAND_LO - lo_w)) / lo_w)
    m = (f > BAND_HI) & (f <= BAND_HI + hi_w)
    g[m] = 0.5 + 0.5 * np.cos(np.pi * (f[m] - BAND_HI) / hi_w)
    g[f > BAND_HI + hi_w] = 0
    return np.fft.irfft(X * g, n)


def yin_pitch(frame: np.ndarray, sr: int = SR):
    """回傳 (頻率 Hz, 非週期性 0~1)；偵測不到回傳 (None, 1.0)"""
    x = bandlimit(frame.astype(np.float64), sr)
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
    if tau is None:                      # 沒有低於門檻（雜訊大）→ 退而求其次
        seg = dprime[tau_min:tau_max]
        gmin = float(seg.min())
        # 不直接取全域最低點（常常落在 2 倍、3 倍週期），而是取「第一個夠接近最低點的谷」
        tau = tau_min + int(np.argmin(seg))
        for t in range(tau_min + 1, tau_max - 1):
            if (dprime[t] <= dprime[t - 1] and dprime[t] <= dprime[t + 1]
                    and dprime[t] <= gmin * 1.15 + 0.02):
                tau = t
                break
        if dprime[tau] > UNVOICED_MAX:
            return None, float(dprime[tau])

    # 3.5 八度修正：如果「兩倍週期」那裡的谷底明顯更深，代表剛才抓到的是 2 倍頻
    #     （筆電麥克風低頻收不好，低音弦的基頻常常很弱）
    for _ in range(2):                   # 最多往下修兩個八度
        t2 = 2 * tau
        if t2 + 3 >= tau_max or dprime[tau] < OCTAVE_MIN_AP:
            break
        lo, hi = t2 - 3, t2 + 4
        t2 = lo + int(np.argmin(dprime[lo:hi]))
        if dprime[t2] < OCTAVE_RATIO * dprime[tau]:
            tau = t2
        else:
            break

    # 4. 拋物線插值，取得小於一個樣本的精度
    if 1 <= tau < tau_max:
        a, b, c = dprime[tau - 1], dprime[tau], dprime[tau + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        shift = max(-1.0, min(1.0, shift))   # 插值位移限制在 ±1 個樣本內（極端情況下避免算出負週期）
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


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SOLFEGE = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]


def note_of(f: float):
    """頻率 → (音名含八度, 唱名, 該音的標準頻率, 偏差 cents)"""
    midi = 69 + 12 * np.log2(f / 440.0)
    n = int(round(midi))
    ref = 440.0 * 2 ** ((n - 69) / 12)
    return f"{NOTE_NAMES[n % 12]}{n // 12 - 1}", SOLFEGE[n % 12], ref, (midi - n) * 100


def meter(c: float) -> str:
    width = 21                          # 指針區寬度，每格 5 cents，範圍 ±50
    pos = int(round(np.clip(c, -50, 50) / 5)) + width // 2
    bar = ["-"] * width
    bar[width // 2] = "|"
    bar[pos] = "●"
    return "[" + "".join(bar) + "]"


def render_note(f: float) -> str:
    name, sol, ref, c = note_of(f)
    return f"{name:>4} {sol:<4}  {f:7.2f} Hz  {meter(c)}  {c:+6.1f} cents"


def render(f: float, locked: str | None) -> str:
    if MODE == "note" and not locked:
        return render_note(f)
    name, ref = nearest_string(f, locked)
    c = cents(f, ref)
    if abs(c) <= 3:
        status = "✓ 準"
    elif c < 0:
        status = "↑ 太低，轉緊"
    else:
        status = "↓ 太高，轉鬆"
    return f"{name:>3}  {f:7.2f} Hz  {meter(c)}  {c:+6.1f} cents  {status}"


class Tuner:
    def __init__(self, locked=None):
        self.locked = locked
        self.history = deque(maxlen=5)   # 最近 5 次結果取中位數，指針比較不會亂跳
        self.last = None                 # 上一個有效結果
        self.missed = 0                  # 連續偵測不到的幀數
        self.hold_frames = int(HOLD_SEC * SR / HOP)
        self.rms = 0.0
        self.raw_f = None                # 診斷用：這幀 YIN 原始抓到的頻率（沒經過任何門檻）
        self.raw_ap = 1.0                # 診斷用：這幀的非週期性（越小越乾淨）
        self.why = ""                    # 診斷用：這幀沒被採用的理由
        self.rms_hist = deque(maxlen=int(8 * SR / HOP))   # 最近 8 秒的音量（估計環境雜訊底）
        self.floor = None                # 環境雜訊底（最近 8 秒音量的第 3 百分位）

    def process(self, frame: np.ndarray):
        """回傳 (頻率, 狀態)；狀態 'live'＝這幀有抓到，'hold'＝暫時保留上一個結果，None＝沒聲音"""
        self.rms = float(np.sqrt(np.mean(frame ** 2)))
        f = None
        self.raw_f, self.raw_ap, self.why = None, 1.0, ""
        self.rms_hist.append(max(self.rms, 1e-7))
        if len(self.rms_hist) >= 10:
            self.floor = min(float(np.percentile(self.rms_hist, getattr(self, "_pct", FLOOR_PCT))), FLOOR_CAP)
        if self.rms < RMS_GATE:
            self.why = "音量低於門檻"
        else:
            f, ap = yin_pitch(frame)
            self.raw_f, self.raw_ap = f, ap
            if f is None:
                self.why = f"沒有明確音高（非週期性 {ap:.2f}）"
            elif ap > QUIET_AP and self.snr_db() < QUIET_SNR_DB:
                f = None                 # 接近環境雜訊又不夠乾淨 → 不更新，改用保留值
                self.why = f"接近雜訊又不夠乾淨（只比雜訊高 {self.snr_db():.0f} dB、非週期性 {ap:.2f}）"
        if f is not None:
            # 新音跟目前結果差超過 60 cents → 換了一個音，清掉舊的歷史
            # （原本是 100 cents，結果剛好差半音的換音會被中位數卡住、漏掉）
            if self.history and abs(cents(f, float(np.median(self.history)))) > 60:
                self.history.clear()
            self.history.append(f)
            self.last = float(np.median(self.history))
            self.missed = 0
            return self.last, "live"
        self.missed += 1
        if self.last is not None and self.missed <= self.hold_frames:
            return self.last, "hold"
        self.history.clear()
        self.last = None
        return None, None

    def snr_db(self) -> float:
        """這幀比環境雜訊底高幾 dB（還沒估出雜訊底時，用音量門檻代替）"""
        floor = self.floor if self.floor is not None else RMS_GATE
        return 20 * np.log10(max(self.rms, 1e-9) / max(floor, 1e-7))


def level_bar(rms: float) -> str:
    """音量條：以 dB 顯示，-60 dB ~ 0 dB 分 8 格"""
    db = 20 * np.log10(max(rms, 1e-6))
    n = int(np.clip((db + 60) / 60 * 8, 0, 8))
    return "▮" * n + "▯" * (8 - n)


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
                f, state = tuner.process(buf)
                vol = f"音量 {level_bar(tuner.rms)}"
                if state == "live":
                    line = f"{render(f, locked)}  {vol}"
                elif state == "hold":
                    line = f"{render(f, locked)}  {vol} (保留)"
                else:
                    line = f"  …  等待撥弦  {vol}"
                sys.stdout.write("\r" + line.ljust(100))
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
        f, state = tuner.process(data[i:i + FRAME])
        if state == "live":
            print(f"{i / SR:6.2f}s  " + render(f, locked)
                  + f"  音量 {level_bar(tuner.rms)}")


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


def _measure(sig):
    """跳過起音，回傳最後一個即時結果"""
    tuner = Tuner()
    est = None
    for i in range(int(0.1 * SR), int(0.7 * SR), HOP):
        r, state = tuner.process(sig[i:i + FRAME])
        est = r if state == "live" else est
    return est


def selftest():
    global MODE, FMAX
    full_fmax = FMAX

    print("【1】調弦模式：六條空弦，各測準音、偏低 20、偏高 15 cents\n")
    MODE, FMAX = "string", FMAX_STRING
    worst = 0.0
    for name, ref in STRINGS.items():
        for detune in (-20, 0, +15):
            true_f = ref * 2 ** (detune / 1200)
            est = _measure(pluck(true_f, dur=1.0, seed=hash(name) % 1000))
            err = cents(est, true_f) if est else float("nan")
            worst = max(worst, abs(err))
            print(f"{name} {detune:+3d}c → {render(est, None)}   (誤差 {err:+.1f} c)")
    print(f"\n調弦模式最大誤差：{worst:.1f} cents\n")

    print("【2】任意音模式：E2 ~ E6 共 49 個半音（含 2 倍頻比基頻強的情況）")
    MODE, FMAX = "note", full_fmax
    wrong, worst = [], 0.0
    for midi in range(40, 89):
        true_f = 440.0 * 2 ** ((midi - 69) / 12)
        est = _measure(pluck(true_f, dur=1.0, seed=midi))
        want = note_of(true_f)[0]
        got = note_of(est)[0] if est else "—"
        if got != want:
            wrong.append(f"{want}→{got}")
        else:
            worst = max(worst, abs(cents(est, true_f)))
    print(f"音名錯誤 {len(wrong)} 個{('：' + ', '.join(wrong)) if wrong else ''}；"
          f"音高最大誤差 {worst:.1f} cents")
    for f in (82.41, 196.0, 261.63, 440.0, 1318.51):
        print("  範例 " + render_note(f))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="最簡化吉他調音器")
    ap.add_argument("--device", type=int, default=None, help="音訊輸入裝置編號")
    ap.add_argument("--mode", choices=["note", "string"], default="note",
                    help="note＝顯示彈出的任何音（預設）；string＝標準調弦")
    ap.add_argument("--string", choices=list(STRINGS), help="鎖定某一條弦（自動切到調弦模式）")
    ap.add_argument("--wav", help="用 WAV 檔測試")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gate", type=float, default=RMS_GATE,
                    help=f"音量門檻，越小越敏感（預設 {RMS_GATE}）")
    ap.add_argument("--yin", type=float, default=YIN_THRESHOLD,
                    help=f"YIN 門檻，越大越寬鬆（預設 {YIN_THRESHOLD}）")
    ap.add_argument("--hold", type=float, default=HOLD_SEC,
                    help=f"聲音消失後保留顯示的秒數（預設 {HOLD_SEC}）")
    a = ap.parse_args()
    RMS_GATE, YIN_THRESHOLD, HOLD_SEC = a.gate, a.yin, a.hold
    MODE = "string" if a.string else a.mode
    if MODE == "string":
        FMAX = FMAX_STRING

    if a.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
    elif a.selftest:
        selftest()
    elif a.wav:
        run_wav(a.wav, a.string)
    else:
        run_live(a.device, a.string)
