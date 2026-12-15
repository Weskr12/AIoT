#!/usr/bin/env python3
"""
敲擊過濾：分辨「撥弦」和「敲到琴體」

問題：敲木吉他琴體會激發音箱共鳴（多半在 100–120 Hz，聽起來像 A2、A#2），
      它的波形很規律，YIN 會把它當成一個音。
差別：
  1. 泛音結構 —— 琴弦振動有一整串整數倍泛音（f, 2f, 3f, 4f…）；
                 音箱共鳴只有一兩個頻率，其餘是雜亂的噪音
  2. 衰減速度 —— 琴弦可以響好幾秒；敲擊的共鳴不到 0.1 秒就消失
做法：每一幀算頻譜，數有幾個明顯的泛音（要比雜訊底高、也不能比最強的泛音弱太多）；
      再看音量比上一幀掉了多少。泛音太少、或掉得太快 → 不像琴弦 → 這一幀不算數。
"""
from __future__ import annotations

import numpy as np

N_FFT = 16384             # 補零到 16384 點，頻率解析度約 2.7 Hz
MAX_FREQ = 5000.0         # 只看 5 kHz 以下的泛音
MAX_HARMONIC = 8          # 最多看到第 8 個泛音
TOL = 0.015               # 泛音的峰值要落在整數倍 ±1.5% 以內（吉他弦的不和諧度遠小於這個）
TOL_HZ = 3.0              # 低頻時至少允許 ±3 Hz（頻譜解析度）
ABOVE_FLOOR_DB = 15.0     # 泛音峰值要比雜訊底高這麼多才算「明顯」
BELOW_PEAK_DB = 40.0      # 也不能比最強的泛音弱超過這麼多
DECAY_DB = 5.0            # 同一個音，音量一幀（46 ms）掉超過這麼多 dB → 太快，像敲擊
SHARED_TOL = 0.03         # 和正在響的音共用的泛音（頻率差 3% 以內）不算


def required_harmonics(f0: float) -> int:
    """低音的泛音多，要求比較嚴；高音能看到的泛音本來就少，要求放寬"""
    if f0 < 400:
        return 3
    if f0 < 1000:
        return 2
    return 1


def harmonic_count(frame: np.ndarray, f0: float, sr: int, sounding: float | None = None) -> int:
    """數這一幀在 f0 的整數倍上有幾個明顯的泛音
    只算「真正的峰值（局部最大）而且準確落在整數倍上」的；
    sounding＝正在響的音的頻率，和它共用的泛音不算（避免把別的音的泛音算給敲擊）"""
    x = frame.astype(np.float64) * np.hanning(len(frame))
    mag = np.abs(np.fft.rfft(x, N_FFT))
    db = 20 * np.log10(mag + 1e-12)
    hz = np.arange(len(mag)) * sr / N_FFT
    band = (hz > 50) & (hz < MAX_FREQ)
    floor = float(np.median(db[band]))
    # 局部最大值（峰值）
    is_peak = np.zeros(len(db), bool)
    is_peak[1:-1] = (db[1:-1] >= db[:-2]) & (db[1:-1] >= db[2:])
    pk_idx = np.where(is_peak & band)[0]
    if len(pk_idx) == 0:
        return 0
    pk_hz, pk_db = hz[pk_idx], db[pk_idx]
    found = []
    for k in range(1, MAX_HARMONIC + 1):
        fk = k * f0
        if fk > MAX_FREQ:
            break
        if sounding and k > 0:
            r = fk / sounding                       # 這個泛音剛好是正在響的音的泛音 → 不算
            if abs(r - round(r)) * sounding < SHARED_TOL * fk and round(r) >= 1:
                continue
        j = int(np.argmin(np.abs(pk_hz - fk)))
        if abs(pk_hz[j] - fk) <= max(TOL * fk, TOL_HZ):
            found.append(float(pk_db[j]))
    if not found:
        return 0
    top = max(found)
    return sum(1 for p in found if p > floor + ABOVE_FLOOR_DB and p > top - BELOW_PEAK_DB)


class KnockFilter:
    def __init__(self, sr: int, enabled: bool = True):
        self.sr = sr
        self.enabled = enabled
        self.prev_m = None
        self.prev_db = None

    def is_string(self, frame: np.ndarray, f0: float, m: int, rms: float,
                  sounding: int | None = None):
        """這一幀像不像琴弦？回傳 (是否像琴弦, 說明)
        sounding＝正在響的音（MIDI）；和它是同一個音時不用檢查"""
        level = 20 * np.log10(max(rms, 1e-9))
        drop = (self.prev_db - level) if (self.prev_m == m and self.prev_db is not None) else 0.0
        self.prev_m, self.prev_db = m, level
        if not self.enabled or m == sounding:
            return True, ""
        sf = 440 * 2 ** ((sounding - 69) / 12) if sounding is not None else None
        n = harmonic_count(frame, f0, self.sr, sf)
        need = required_harmonics(f0)
        if sf is not None and abs(sf / f0 - round(sf / f0)) < SHARED_TOL * sf / f0:
            need = max(1, need - 1)   # 共用的泛音被扣掉了，要求放寬一個
        if n < need:
            return False, f"泛音只有 {n} 個（琴弦至少 {need} 個）"
        if drop > DECAY_DB:
            return False, f"音量 46 ms 內掉了 {drop:.0f} dB（太快）"
        return True, f"泛音 {n} 個"

    def silence(self):
        self.prev_m = self.prev_db = None


# ---------- 測試 ----------
def knock(sr, f_body=113.0, dur=0.4, seed=0, amp=0.5):
    """模擬敲琴體：一個很短的寬頻敲擊聲＋幾個快速衰減的音箱共鳴（頻率不是整數倍）"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    click = np.zeros_like(t)
    n = int(0.004 * sr)
    click[:n] = rng.standard_normal(n) * np.linspace(1, 0, n)
    body = (1.0 * np.exp(-t / 0.06) * np.sin(2 * np.pi * f_body * t)
            + 0.35 * np.exp(-t / 0.04) * np.sin(2 * np.pi * f_body * 2.04 * t + 1)   # 面板共鳴
            + 0.2 * np.exp(-t / 0.03) * np.sin(2 * np.pi * f_body * 3.4 * t + 2))   # 其他模態
    out = 0.6 * click + body
    return (out / np.abs(out).max() * amp).astype(np.float32)


def laptop_mic(x, sr):
    """模擬筆電麥克風：150 Hz 以下大幅衰減（一階高通兩次）"""
    a = np.exp(-2 * np.pi * 150 / sr)
    for _ in range(2):
        y = np.zeros_like(x)
        for i in range(1, len(x)):
            y[i] = a * (y[i - 1] + x[i] - x[i - 1])
        x = y
    return x.astype(np.float32)


def selftest():
    import tuner as T
    from notegate import NoteGate
    sr = T.SR
    rng = np.random.default_rng(1)

    def detect(sig, enabled=True):
        tu, gate, kf = T.Tuner(), NoteGate(), KnockFilter(sr, enabled)
        buf = np.zeros(T.FRAME, dtype=np.float32)
        notes = []
        for i in range(0, len(sig) - T.HOP, T.HOP):
            buf = np.roll(buf, -T.HOP)
            buf[-T.HOP:] = sig[i:i + T.HOP]
            f, st = tu.process(buf)
            if f is None:
                kf.silence()
                gate.step(None, False)
                continue
            m = int(round(69 + 12 * np.log2(f / 440)))
            live = st == "live"
            if live and not kf.is_string(buf, f, m, tu.rms, gate.cur)[0]:
                gate.reject()
                live = False
            new = gate.step(m, live)
            if new is not None:
                notes.append(new)
        return notes

    ok_all = True
    for mic in ("一般麥克風", "筆電麥克風（低頻衰減）"):
        print(f"【{mic}】")
        # 1) 單獨敲琴體：不同共鳴頻率、不同力道
        fp = {True: 0, False: 0}
        for k, fb in enumerate((98, 105, 110, 113, 117, 125, 140, 180, 220, 260)):
            sig = np.concatenate([np.zeros(2048, np.float32), knock(sr, fb, seed=k, amp=rng.uniform(.2, .6)),
                                  np.zeros(sr // 2, np.float32)])
            sig += 0.002 * rng.standard_normal(len(sig)).astype(np.float32)
            if mic != "一般麥克風":
                sig = laptop_mic(sig, sr)
            for en in (False, True):
                fp[en] += len(detect(sig, en))
        print(f"  敲琴體 10 次（共鳴 98–260 Hz）：關閉過濾誤判 {fp[False]} 個音，開啟過濾誤判 {fp[True]} 個音")
        # 2) 真的撥弦：E2 ~ E6 全部 49 個音，不能被誤殺
        lost = []
        for m in range(40, 89):
            s = T.pluck(440 * 2 ** ((m - 69) / 12), dur=0.8, seed=m) * 0.3
            s = np.concatenate([np.zeros(2048, np.float32), s]).astype(np.float32)
            if mic != "一般麥克風":
                s = laptop_mic(s, sr)
            got = detect(s, True)
            if got != [m]:
                lost.append((m, got))
        print(f"  撥弦 49 個音（E2–E6）：被誤殺 {len(lost)} 個" + (f"：{lost}" if lost else ""))
        # 3) 旋律中間夾著敲擊
        mel = [57, 60, 62, 64, 62, 60]
        parts = []
        for i, m in enumerate(mel):
            parts.append(T.pluck(440 * 2 ** ((m - 69) / 12), dur=0.6, seed=m) * 0.3)
            if i in (1, 3):                                # 兩個音之間敲一下（停頓中）
                parts.append(np.zeros(int(sr * 0.5), np.float32))
                parts.append(knock(sr, 112, seed=i, amp=0.4))
                parts.append(np.zeros(int(sr * 0.3), np.float32))
        sig = np.concatenate(parts).astype(np.float32)
        sig[int(sr * 0.25):int(sr * 0.25) + int(sr * 0.4)] += knock(sr, 115, seed=9, amp=0.3)  # 邊彈邊敲
        sig += 0.002 * rng.standard_normal(len(sig)).astype(np.float32)
        if mic != "一般麥克風":
            sig = laptop_mic(sig, sr)
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        nm = lambda m: f"{names[m % 12]}{m // 12 - 1}"
        off, on = detect(sig, False), detect(sig, True)
        print(f"  旋律 {' '.join(nm(m) for m in mel)}（中間敲 3 次）")
        print(f"    關閉過濾：{' '.join(nm(m) for m in off)}")
        print(f"    開啟過濾：{' '.join(nm(m) for m in on)}")
        ok = fp[True] == 0 and not lost and on == mel
        ok_all &= ok
        print(f"  {'✓' if ok else '✗'}")
    return ok_all


if __name__ == "__main__":
    selftest()
