#!/usr/bin/env python3
"""
音符確認＋抗干擾：把每一幀的音高變成「彈了一個新音」的事件，並忽略離群的高音

為什麼需要：吉他和環境常常有短暫的干擾 —— 泛音、碰到別條弦、雜音、口哨聲……
           YIN 在這些瞬間可能抓到一個很高的音，如果直接當成新音，畫面和把位推論都會被拉走。
想法：真的彈出來的音會持續一段時間，干擾通常很短暫。
      所以「離群的高音」要連續出現比較久才接受，撐不到就忽略。

離群的判斷（符合任一個）：
  1. 比最近幾個音的中位數高出超過 outlier_semitones 個半音（預設 12，一個八度）
  2. 比正在響的音高出超過 outlier_semitones 個半音
  3. 剛好是正在響的音的泛音位置（高 12、19、24 個半音）—— 吉他最常見的誤判
"""
from __future__ import annotations

from statistics import median

import numpy as np

HARMONICS = (12, 19, 24)        # 2 倍、3 倍、4 倍頻 相對於基頻的半音數


class NoteGate:
    """把每一幀的音高（連續的 MIDI 值）變成「彈了一個新音」的事件

    判斷規則：
      遲滯     要離開目前的音，音高必須偏離超過 0.5 + hysteresis 個半音（預設 75 cents），
               避免音高剛好在兩個半音中間時來回跳（A2、A#2、A2、A#2…）
      撥弦     有偵測到撥弦（音量突然上升）的音，連續 confirm_frames 幀就確認（約 93 ms）；
               沒有撥弦動作的音高變化（搥弦、滑音、尾音飄移、雜音）要穩定 stable_frames 幀（約 185 ms）
      間隔     兩個不同的音之間至少相隔 refractory_frames 幀（約 93 ms）
      重複撥弦 同一個音有撥弦動作、「這個音自己的泛音」能量上升 3 dB 以上、距離上一個音至少 repluck_frames 幀
               （約 185 ms）——只看自己的泛音，干擾或下一個音的能量在別的頻率上，不會誤判
               → 也算一個新音（例如 E4 E4 E4）
      離群高音 比最近的音高出太多、或剛好是正在響的音的泛音 → 要撐 outlier_frames 幀才接受
    """

    def __init__(self, confirm_frames: int = 2, outlier_semitones: int = 12,
                 outlier_frames: int = 6, context: int = 5,
                 lowest: int = 40, highest: int = 88,
                 hysteresis: float = 0.25, stable_frames: int = 4, refractory_frames: int = 2,
                 repluck: bool = True, repluck_frames: int = 4, repluck_rise_db: float = 3.0):
        self.confirm_frames = confirm_frames        # 有撥弦動作的新音：連續幾幀才確認
        self.stable_frames = stable_frames          # 沒有撥弦動作的音高變化：要穩定幾幀
        self.refractory_frames = refractory_frames  # 兩個不同的音之間至少相隔幾幀
        self.repluck = repluck                      # 偵測同一個音重撥
        self.repluck_frames = repluck_frames        # 重撥：距離上一個音至少幾幀
        self.repluck_rise_db = repluck_rise_db      # 重撥：音量至少上升幾 dB
        self.hysteresis = hysteresis                # 離開目前的音要多偏離幾個半音（0 = 不用遲滯）
        self.outlier_semitones = outlier_semitones  # 0 = 關閉抗干擾
        self.outlier_frames = outlier_frames        # 離群高音：連續幾幀才確認
        self.context = context                      # 用最近幾個音當比較基準
        self.lowest, self.highest = lowest, highest # 吉他音域 E2(40) ~ E6(88)；範圍外的音不算數
        self.recent: list[int] = []
        self.cur: int | None = None                 # 目前確認的音
        self.pend: int | None = None                # 候選新音
        self.count = 0
        self.since_onset = 999                      # 距離上一次撥弦動作幾幀
        self.since_note = 999                       # 距離上一次確認新音幾幀
        self.ignored: list[int] = []                # 被忽略的離群音（給畫面顯示）
        self.last_reason = ""                       # 上一個新音是怎麼被確認的（除錯用）
        self.last_frames_back = 0                   # 上一個新音的開頭在幾幀之前（算撥弦時間用）

    def quantize(self, mf: float) -> int:
        """連續的 MIDI 值 → 音（有遲滯：還在目前的音 ±(0.5+hysteresis) 以內就算目前的音）"""
        if self.cur is not None and abs(mf - self.cur) < 0.5 + self.hysteresis:
            return self.cur
        return int(round(mf))

    def is_outlier(self, m: int) -> bool:
        if self.outlier_semitones <= 0:
            return False
        ctx = self.recent[-self.context:]
        if ctx and m - median(ctx) > self.outlier_semitones:
            return True
        if self.cur is not None and (m - self.cur > self.outlier_semitones
                                     or (m - self.cur) in HARMONICS):
            return True
        return False

    def _drop_pending(self):
        """候選音沒撐到就消失：如果它是離群音、而且照一般標準會被接受 → 記為「忽略」"""
        if (self.pend is not None and self.count >= self.confirm_frames
                and self.is_outlier(self.pend)):
            self.ignored.append(self.pend)
        self.pend, self.count = None, 0

    def _accept(self, m: int, reason: str, frames_back: int = 0) -> int:
        self.last_frames_back = frames_back
        self.cur, self.pend, self.count = m, None, 0
        self.since_note = 0
        self.recent = (self.recent + [m])[-self.context:]
        self.last_reason = reason
        return m

    def step(self, mf: float | None, live: bool, onset: bool = False,
             rise_db: float = 0.0) -> int | None:
        """每一幀呼叫一次。
        mf    ＝這幀的音高（連續的 MIDI 值，例如 57.3；None＝靜音）
        live  ＝這幀有沒有真的抓到音高（不是保留顯示、也沒被當成雜音）
        onset ＝這幀有沒有偵測到撥弦動作（頻譜通量或音量突然上升）
        rise_db＝目前這個音的泛音能量比前幾幀最低點高出幾 dB（判斷同一個音重撥用）
        確認了新音就回傳它（MIDI 整數），否則回傳 None"""
        self.since_note += 1
        self.since_onset = 0 if onset else self.since_onset + 1
        if mf is None:                    # 靜音
            self._drop_pending()
            self.cur = None
            return None
        m = self.quantize(mf)
        if not (self.lowest <= m <= self.highest):   # 超出吉他音域：不算數
            live = False
        if not live:
            return None
        if m == self.cur:
            self._drop_pending()
            # 同一個音又撥了一次（有撥弦動作、音量明顯上升、離上一個音夠久）→ 也算新音
            if (self.repluck and self.since_onset <= 1 and rise_db >= self.repluck_rise_db
                    and self.since_note >= self.repluck_frames):   # 撥弦動作和音量上升可以差一幀
                return self._accept(m, "重複撥弦", min(self.since_onset, 1))
            return None
        if m != self.pend:
            self._drop_pending()
            self.pend = m
        self.count += 1
        plucked = self.since_onset <= self.count     # 這個候選音開始前後有撥弦動作
        need = self.confirm_frames if plucked else self.stable_frames
        if self.is_outlier(m):
            need = max(need, self.outlier_frames)
        if self.count >= need and self.since_note >= self.refractory_frames:
            back = self.since_onset if plucked else self.count - 1
            return self._accept(m, "撥弦" if plucked else "音高穩定（搥弦／滑音）", back)
        return None

    def wait_reason(self) -> str:
        """候選新音還沒被接受的原因（診斷用）"""
        if self.pend is None:
            return ""
        plucked = self.since_onset <= self.count
        need = self.confirm_frames if plucked else self.stable_frames
        outlier = self.is_outlier(self.pend)
        if outlier:
            need = max(need, self.outlier_frames)
        if self.since_note < self.refractory_frames:
            return "和上一個音太近（間隔不到 93 ms）"
        why = "離群高音，要撐久一點" if outlier else ("有撥弦動作" if plucked else "沒偵測到撥弦動作，要穩定久一點")
        return f"等待確認：{why}（{self.count}/{need} 幀）"

    def reject(self):
        """這一幀被判定為雜音（例如敲到琴體）→ 候選音作廢，要重新累積"""
        self.pend, self.count = None, 0

    def new_phrase(self):
        """新的一段樂句：比較基準重新開始"""
        self.recent = []


class OnsetDetector:
    """撥弦偵測（spectral flux，頻譜通量）

    比較前後兩幀的頻譜，算「新冒出來的頻率成分」有多少（只算變大的部分，再除以總量）：
      同一個音持續響、衰減、抖音、尾音飄移、環境雜音 → 約 0.07–0.09
      換音（新音的泛音整組冒出來）              → 約 0.26–0.33
      同一個音重撥                             → 約 0.18–0.33
    超過門檻（預設 0.15，或最近幾幀中位數的 2 倍，取大的）就算有撥弦動作。
    另外音量突然上升 6 dB 以上也算（從安靜到撥弦）。
    """

    def __init__(self, sr: int = 44100, threshold: float = 0.15, rise_db: float = 6.0):
        self.sr = sr
        self.threshold = threshold
        self.rise_db = rise_db
        self.prev = None
        self.flux_hist: list[float] = []
        self.db_hist: list[float] = []
        self.last_flux = 0.0
        self.last_rise = 0.0                    # 這幀音量比前幾幀最低點高出幾 dB

    def step(self, frame: np.ndarray, rms: float) -> bool:
        n = len(frame)
        mag = np.abs(np.fft.rfft(frame.astype(np.float64) * np.hanning(n)))
        hz = np.arange(len(mag)) * self.sr / n
        self.mag, self.hz = mag, hz             # 留給「同一個音重撥」判斷用
        L = np.log1p(1000 * mag[(hz > 60) & (hz < 5000)])
        if self.prev is None:
            self.prev = np.zeros_like(L)
        flux = float(np.sum(np.maximum(L - self.prev, 0)) / (np.sum(L) + 1e-9))
        self.prev = L
        self.last_flux = flux
        thr = max(self.threshold, 2.0 * float(np.median(self.flux_hist))) if self.flux_hist else self.threshold
        self.flux_hist = (self.flux_hist + [flux])[-20:]
        db = 20 * np.log10(max(rms, 1e-9))
        self.last_rise = (db - min(self.db_hist)) if self.db_hist else 0.0
        rise = bool(self.db_hist) and self.last_rise >= self.rise_db
        self.db_hist = (self.db_hist + [db])[-3:]
        return flux >= thr or rise

    def harmonic_db(self, f0: float, k_max: int = 8, tol: float = 0.015) -> float:
        """這一幀在 f0 的整數倍（泛音）上的能量（dB）"""
        e = 0.0
        for k in range(1, k_max + 1):
            sel = np.abs(self.hz - k * f0) <= max(tol * k * f0, 6.0)
            if sel.any():
                e += float(np.max(self.mag[sel]) ** 2)
        return 10 * np.log10(e + 1e-12)


# ---------- 測試：合成音＋干擾，跑完整的 YIN → NoteGate 流程 ----------
def selftest():
    import numpy as np
    import tuner as T

    rng = np.random.default_rng(7)
    sr = T.SR

    def note(m, dur):
        return T.pluck(440 * 2 ** ((m - 69) / 12), dur=dur, seed=m) * 0.3

    def burst(m, dur, amp=0.25):
        """短暫的干擾：純音（像泛音、口哨、碰到別條弦）"""
        t = np.arange(int(sr * dur)) / sr
        env = np.sin(np.pi * t / dur) ** 2
        return (amp * env * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t)).astype(np.float32)

    # 旋律：C4 D4 E4 F4 G4 E5（真的往上跳八度，撐 0.6 秒）
    # 干擾：D4 上疊 C6 120 ms、F4 上疊它的 2 倍頻 F5 150 ms、G4 上疊 B5 100 ms
    melody = [(60, 0.6), (62, 0.6), (64, 0.6), (65, 0.6), (67, 0.6), (76, 0.6)]
    sig = np.concatenate([note(m, d) for m, d in melody]).astype(np.float32)
    inj = [(0.6 + 0.20, 84, 0.12), (1.8 + 0.20, 77, 0.15), (2.4 + 0.25, 83, 0.10)]
    for t0, m, d in inj:
        b = burst(m, d)
        i = int(t0 * sr)
        sig[i:i + len(b)] += b
    sig += 0.002 * rng.standard_normal(len(sig)).astype(np.float32)

    def run(gate):
        tuner = T.Tuner()
        buf = np.zeros(T.FRAME, dtype=np.float32)
        got = []
        for i in range(0, len(sig) - T.HOP, T.HOP):
            buf = np.roll(buf, -T.HOP)
            buf[-T.HOP:] = sig[i:i + T.HOP]
            f, state = tuner.process(buf)
            m = None if f is None else int(round(69 + 12 * np.log2(f / 440)))
            ev = gate.step(m, state == "live")
            if ev is not None:
                got.append(ev)
        return got

    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    nm = lambda m: f"{names[m % 12]}{m // 12 - 1}"
    want = [m for m, _ in melody]
    off = run(NoteGate(outlier_semitones=0))
    g = NoteGate()
    on = run(g)
    print("實際旋律        ：", " ".join(nm(m) for m in want))
    print("干擾            ：", "、".join(f"{nm(m)} {int(d * 1000)} ms" for _, m, d in inj))
    print("關閉抗干擾      ：", " ".join(nm(m) for m in off))
    print("開啟抗干擾      ：", " ".join(nm(m) for m in on),
          f"（忽略 {len(g.ignored)} 個：{' '.join(nm(m) for m in g.ignored)}）")
    ok = on == want
    print("✓ 干擾全部濾掉，真的八度跳躍 E5 保留" if ok else "✗ 結果和實際旋律不同")
    return ok


if __name__ == "__main__":
    selftest()
