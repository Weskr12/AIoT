#!/usr/bin/env python3
"""
音符偵測流程：每 46 ms 一幀
  音訊 → YIN 音高（tuner）→ 撥弦偵測（音量突然上升）→ 敲擊過濾（泛音、衰減）→ 新音判斷（遲滯、撥弦、間隔、離群）

時間尺度（44.1 kHz、每幀前進 2048 點）：
  每 46 ms 分析一次，每次看最近 93 ms 的聲音
  有撥弦動作的新音：連續 2 幀（約 93 ms）確認
  沒有撥弦動作的音高變化（搥弦、滑音、尾音飄移、雜音）：要穩定 4 幀（約 185 ms）
  兩個不同的音之間至少相隔 2 幀（約 93 ms）；同一個音重撥至少相隔 4 幀（約 185 ms）
  音量：新音不能比最近彈的音小 level_drop_db 以上（預設 20 dB，約小 10 倍）——
        過濾比吉他小聲很多的背景聲音（市電嗡嗡聲、風扇、遠處說話、電視）；停頓越久門檻越寬鬆
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import tuner as T
from knockfilter import KnockFilter
from notegate import NoteGate, OnsetDetector


# 斷音（音符放開）與重撥的判斷寬鬆程度
#   drop  ：這個音自己的泛音比剛撥時小這麼多 dB → 放開（連續 2 幀）。按著的長音也會慢慢衰減，
#           這個值太小長音會被切斷，所以三種模式都維持 35 dB
#   fast  ：約 93 ms 內掉這麼多 dB → 用手止音了，馬上算放開（None＝不看）。
#           自然衰減就算是高音也大約每秒 40 dB 以內（93 ms 不到 4 dB），不會誤判
#   rp_fr ：同一個音重撥，距離上一個音至少幾幀；rp_db：泛音至少上升幾 dB
RELEASE_MODES = {
    "easy":   dict(drop=35.0, fast=7.0, rp_fr=3, rp_db=2.0),    # 容易斷（預設）
    "normal": dict(drop=35.0, fast=10.0, rp_fr=4, rp_db=3.0),   # 一般
    "hard":   dict(drop=35.0, fast=None, rp_fr=4, rp_db=3.0),   # 不容易斷（修改前的行為）
}


@dataclass
class Frame:
    f: float | None          # 這幀的頻率（保留顯示時是上一個值）
    state: str | None        # "live"、"hold" 或 None（靜音）
    mf: float | None         # 連續的 MIDI 值
    m: int | None            # 量化後的音（有遲滯）
    live: bool               # 這幀算數（真的抓到音高、而且不像雜音）
    new: int | None          # 確認了新音就是它
    rejected: str            # 被敲擊過濾擋掉的理由（沒擋就是空字串）
    onset: bool              # 偵測到撥弦動作
    rms: float
    t: float = 0.0           # 這一幀最新一個樣本的時間（秒，從開始收音算起）
    onset_time: float | None = None   # 新音的撥弦時間（秒）
    released: bool = False   # 目前的音放開了（聲音很小、泛音比剛撥時小很多，或突然變小＝止音）
    release_time: float | None = None   # 放開的時間（秒，用原始波形精修過）


class NoteDetector:
    def __init__(self, knock_filter: bool = True, level_drop_db: float = 20.0, release: str = "easy",
                 **gate_kwargs):
        self.level_drop_db = level_drop_db      # 0 = 關閉音量比較
        self.note_db = None                     # 最近彈的音「自己的泛音」能量（dB），停頓時每秒降 1 dB
        self.note_peak = None                   # 最近彈的音剛撥下去時的整體音量（dB，判斷放開用）
        rel = RELEASE_MODES[release]
        gate_kwargs.setdefault("repluck_frames", rel["rp_fr"])
        gate_kwargs.setdefault("repluck_rise_db", rel["rp_db"])
        self.rel = rel
        self.cur_hdb = None                     # 目前這個音自己的泛音能量（這一幀）
        self.h_peak = None                      # 這個音剛撥下去時泛音能量的最大值
        self.h_hist: list[float] = []           # 這個音最近幾幀的泛音能量
        self.tuner = T.Tuner()
        self.kf = KnockFilter(T.SR, knock_filter)
        self.onset = OnsetDetector(T.SR)
        self.gate = NoteGate(**gate_kwargs)
        self.buf = np.zeros(T.FRAME, dtype=np.float32)
        self.harm_hist: list[float] = []        # 目前這個音的泛音能量（最近幾幀）
        self.harm_note = None
        self.n = 0                              # 已處理的幀數
        self.raw = np.zeros(T.HOP * 8, dtype=np.float32)   # 最近約 0.37 秒的原始波形（精修撥弦時間用）
        self.last_onset = -1.0                  # 上一個音的撥弦時間
        self.sounding = False                   # 目前有沒有音在響（給「放開」判斷）
        self.since_new = 0                      # 距離新音確認幾幀
        self.quiet = 0                          # 連續很小聲的幀數

    def set_release(self, mode: str):
        """切換斷音模式（容易斷／一般／不容易斷）"""
        rel = RELEASE_MODES[mode]
        self.rel = rel
        self.gate.repluck_frames = rel["rp_fr"]
        self.gate.repluck_rise_db = rel["rp_db"]

    def _harmonic_rise(self) -> float:
        """目前確認的音，自己的泛音能量比前幾幀最低點高出幾 dB（判斷重撥用）"""
        cur = self.gate.cur
        if cur is None:
            self.harm_hist, self.harm_note = [], None
            return 0.0
        if cur != self.harm_note:
            self.harm_hist, self.harm_note = [], cur
        db = self.onset.harmonic_db(440 * 2 ** ((cur - 69) / 12))
        self.cur_hdb = db
        rise = db - min(self.harm_hist) if self.harm_hist else 0.0
        self.harm_hist = (self.harm_hist + [db])[-3:]
        return rise

    def push(self, block: np.ndarray) -> Frame:
        fr = self._push(block)
        fr.t = self.n * T.HOP / T.SR
        if fr.new is not None:
            # 粗估：撥弦動作那一幀「最新 46 ms」的中間；再用原始波形精修到約 6 ms
            back = self.gate.last_frames_back
            rough = (self.n - back) * T.HOP / T.SR - T.HOP / (2 * T.SR)
            fr.onset_time = self._refine_onset(rough) if "撥" in self.gate.last_reason else rough
            self.last_onset = fr.onset_time
            self.sounding, self.quiet = True, 0
            self.h_peak, self.h_hist, self.since_new = None, [], 0
        elif self.sounding:
            self.since_new += 1
            h = self.cur_hdb
            if h is not None and self.since_new <= 3:          # 剛撥下去那幾幀：記泛音能量的最大值
                self.h_peak = h if self.h_peak is None else max(self.h_peak, h)
            db = 20 * np.log10(max(fr.rms, 1e-9))
            peak = self.note_peak if self.note_peak is not None else db
            # 「變很小」看整體音量（和修改前一樣）；「突然變小」看這個音自己的泛音（下面的 muted）
            quiet = fr.rms < 2 * T.RMS_GATE or db < peak - self.rel["drop"]
            self.quiet = self.quiet + 1 if quiet else 0
            muted = False
            if self.rel["fast"] is not None and h is not None and len(self.h_hist) >= 2 \
                    and self.since_new > 3 and self.h_peak is not None:
                # 約 93 ms 內這個音的泛音掉很多、而且已經比剛撥時小 6 dB 以上 → 用手止音了
                muted = self.h_hist[-2] - h >= self.rel["fast"] and h < self.h_peak - 6
            if h is not None:
                self.h_hist = (self.h_hist + [h])[-3:]
            if self.quiet >= 2 or muted:        # 放開了
                fr.released = True
                fr.release_time = self._refine_release(fr.t)
                self.sounding = False
        return fr

    def _refine_release(self, t_now: float) -> float:
        """在最近約 0.3 秒的原始波形裡，找能量下降最多的那一刻（每 256 點約 6 ms 一格）"""
        B = 256
        x = self.raw.astype(np.float64)
        e = 10 * np.log10(np.add.reduceat(x * x, np.arange(0, len(x), B)) + 1e-12)
        t_blk = t_now - (len(x) - np.arange(0, len(x), B)) / T.SR      # 每格開頭的時間
        best, t_best = 0.0, None
        for i in range(3, len(e) - 2):
            if t_blk[i] < max(self.last_onset + 0.05, t_now - 0.30):  # 不早於這個音撥弦後 50 ms
                continue
            drop = np.mean(e[i - 3:i]) - np.mean(e[i:i + 2])            # 前 18 ms 平均 − 後 12 ms 平均
            if drop > best:
                best, t_best = drop, t_blk[i]
        # 掉得夠明顯（6 dB 以上）才用精修的時間；否則用「這一幀最新 46 ms 的開頭」
        return float(t_best) if (t_best is not None and best >= 6) else t_now - T.HOP / T.SR

    def _refine_onset(self, rough: float) -> float:
        """在粗估時間前後，找高頻能量突然暴增的那一刻（每 256 點約 6 ms 一格）"""
        x = np.diff(self.raw, prepend=self.raw[0])          # 一階差分：強調撥弦的瞬間（高頻）
        B = 256
        e = np.log10(np.add.reduceat(x * x, np.arange(0, len(x), B)) + 1e-12)
        t_end = self.n * T.HOP / T.SR
        t_blk = t_end - (len(x) - np.arange(0, len(x), B) - B / 2) / T.SR   # 每格中間的時間
        rise = np.full(len(e), -np.inf)
        for i in range(2, len(e)):
            rise[i] = e[i] - np.mean(e[max(0, i - 4):i])      # 比前面約 25 ms 的平均高多少
        # 在粗估時間前 150 ms 到後 60 ms 之間找，而且要在上一個音的撥弦點 40 ms 之後
        ok = (t_blk >= rough - 0.15) & (t_blk <= rough + 0.06) & (t_blk > self.last_onset + 0.04)
        if not ok.any() or not np.isfinite(rise[ok]).any():
            return rough
        i = int(np.argmax(np.where(ok, rise, -np.inf)))
        return float(t_blk[i] - B / (2 * T.SR)) if rise[i] > 0.3 else rough

    def _push(self, block: np.ndarray) -> Frame:
        self.n += 1
        self.raw = np.roll(self.raw, -T.HOP)
        self.raw[-T.HOP:] = block
        self.buf = np.roll(self.buf, -T.HOP)
        self.buf[-T.HOP:] = block
        f, state = self.tuner.process(self.buf)
        rms = self.tuner.rms
        onset = self.onset.step(self.buf, rms) and rms >= T.RMS_GATE
        if f is None:
            self.kf.silence()
            self.gate.step(None, False, onset)
            return Frame(None, None, None, None, False, None, "", onset, rms)
        mf = 69 + 12 * np.log2(f / 440.0)
        m = self.gate.quantize(mf)
        live, why = state == "live", ""
        db = 20 * np.log10(max(rms, 1e-9))
        if self.note_db is not None:
            self.note_db -= 1.0 * T.HOP / T.SR               # 停頓越久，門檻越寬鬆（每秒 1 dB）
        # 音量比較看的是「這個音高自己的泛音」有多大聲，不是整體音量
        # （否則下一個音撥下去的瞬間，背景聲音的音高會搭便車混過去）
        f_cand = self.tuner.raw_f if self.tuner.raw_f is not None else f
        hdb = self.onset.harmonic_db(f_cand)
        if live and m != self.gate.cur and self.level_drop_db > 0 and self.note_db is not None \
                and hdb < self.note_db - self.level_drop_db:
            self.gate.reject()                                # 比最近彈的音小太多 → 背景聲音
            live, why = False, f"這個音的泛音比最近彈的音小 {self.note_db - hdb:.0f} dB（背景聲音）"
        if live:
            # 數泛音要用這一幀 YIN 實際抓到的頻率（調音器平滑過的值在換音時會偏掉，泛音位置就對不上）
            f_raw = self.tuner.raw_f if self.tuner.raw_f is not None else f
            ok, reason = self.kf.is_string(self.buf, f_raw, m, rms, self.gate.cur)
            if not ok:
                self.gate.reject()
                live, why = False, reason
        new = self.gate.step(mf, live, onset, self._harmonic_rise())
        if new is not None:
            # 確認了新音（包含重撥）→ 泛音能量的比較基準從現在重新開始，
            # 否則撥弦後能量還在往上爬的那幾幀，會被當成又撥了一次
            self.harm_hist = []
        if live and (new is not None or (m == self.gate.cur and self.gate.since_note <= 2)):
            # 記錄新音剛撥下去那幾幀，它自己的泛音最大有多大聲
            self.note_db = hdb if new is not None or self.note_db is None else max(self.note_db, hdb)
            self.note_peak = db if new is not None or self.note_peak is None else max(self.note_peak, db)
        return Frame(f, state, mf, m, live, new, why, onset, rms)


# ---------- 測試：會「爆音」的情境，新舊判斷規則對照 ----------
OLD = dict(hysteresis=0.0, stable_frames=2, refractory_frames=0, repluck=False, level_drop_db=0)  # 修改前的規則


def detect(sig, **kw):
    d = NoteDetector(**kw)
    old_onset = kw == OLD
    notes = []
    for i in range(0, len(sig) - T.HOP, T.HOP):
        fr = d.push(sig[i:i + T.HOP])
        if fr.new is not None:
            notes.append(fr.new)
    return notes


def tone(freq_fn, dur, decay=1.2, harmonics=10, seed=0):
    """頻率會隨時間變的撥弦音（用來做抖音、飄移、搥弦）：freq_fn(t) 回傳每個時間點的頻率"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(T.SR * dur)) / T.SR
    f = freq_fn(t)
    phase = 2 * np.pi * np.cumsum(f) / T.SR
    out = np.zeros_like(t)
    for k in range(1, harmonics + 1):
        out += (1 / k) * np.exp(-(decay + 0.6 * k) * t) * np.sin(k * phase + rng.uniform(0, 6))
    return (out / np.abs(out).max() * 0.3).astype(np.float32)


def hz(m, cents=0.0):
    return 440 * 2 ** ((m - 69 + cents / 100) / 12)


def selftest():
    rng = np.random.default_rng(3)
    sr = T.SR
    noise = lambda n, a: (a * rng.standard_normal(n)).astype(np.float32)
    cases = []

    # 1) 弦調得偏高 45 cents，加上一點抖音 → 音高在兩個半音中間來回
    s = tone(lambda t: hz(45, 45 + 8 * np.sin(2 * np.pi * 5 * t)), 2.5, decay=0.4)
    cases.append(("音在兩個半音中間（A2 偏高 45 cents＋抖音）", s + noise(len(s), .002), [45, 46]))

    # 2) 尾音飄移：撥下去偏高 40 cents，衰減時慢慢往下飄 90 cents
    s = tone(lambda t: hz(57, 40 - 90 * np.minimum(t / 2.0, 1)), 2.5, decay=0.5)
    cases.append(("尾音音高飄移（A3 +40 → −50 cents）", s + noise(len(s), .002), [57]))

    # 3) 小雜音：兩個音中間 1.5 秒的環境雜音（帶通的嗡嗡聲＋隨機雜音）
    t = np.arange(int(sr * 1.5)) / sr
    hum = 0.004 * np.sin(2 * np.pi * 120 * t) * (1 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
    s = np.concatenate([T.pluck(hz(64), 0.6, seed=1) * 0.3, (hum + 0.004 * rng.standard_normal(len(t))).astype(np.float32),
                        T.pluck(hz(67), 0.6, seed=2) * 0.3])
    cases.append(("兩個音中間有小雜音（嗡嗡聲＋雜訊）", s, [64, 67]))

    # 4) 快速音階：每個音 0.15 秒（約每秒 6.7 個音）
    mel = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]
    s = np.concatenate([T.pluck(hz(m), 0.15, seed=m) * 0.3 for m in mel])
    cases.append(("快速音階（每個音 0.15 秒）", s + noise(len(s), .002), mel))

    # 5) 搥弦／勾弦：音高改變但沒有新的撥弦動作，每個音 0.3 秒
    seq = [57, 59, 60, 59, 57]
    edges = np.arange(1, len(seq)) * 0.3
    s = tone(lambda t: hz(np.array(seq)[np.searchsorted(edges, t, side="right")]), 1.5, decay=0.3)
    cases.append(("搥弦／勾弦（沒有新的撥弦，每個音 0.3 秒）", s + noise(len(s), .002), seq))

    # 6) 同一個音連續撥 4 次
    s = np.concatenate([T.pluck(hz(64), 0.4, seed=i) * 0.3 for i in range(4)])
    cases.append(("同一個音連續撥 4 次（E4 E4 E4 E4）", s + noise(len(s), .002), [64, 64, 64, 64]))

    # 7) 背景人聲（音高一直滑動、一個一個音節，比吉他小 20 dB）
    t = np.arange(int(sr * 3.0)) / sr
    f0 = 150 + 60 * np.sin(2 * np.pi * 0.8 * t) + 30 * np.sin(2 * np.pi * 2.3 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    v = sum((1 / k) * np.sin(k * ph) for k in range(1, 12))
    env = np.convolve((np.sin(2 * np.pi * 3.2 * t) > 0.2).astype(float), np.ones(400) / 400, "same")
    v = (0.008 * v * env / np.abs(v).max()).astype(np.float32)
    s = np.concatenate([T.pluck(hz(60), 0.8, seed=1) * 0.3, v, T.pluck(hz(64), 0.8, seed=2) * 0.3])
    cases.append(("背景人聲（音高一直滑動，比吉他小 20 dB 以上）", s + noise(len(s), .001), [60, 64]))

    # 8) 市電嗡嗡聲（60 Hz 的倍頻 120、180、240… Hz），在兩個音中間
    t = np.arange(int(sr * 2.0)) / sr
    hum = sum(0.006 / k * np.sin(2 * np.pi * 60 * k * t + k) for k in range(2, 8)).astype(np.float32)
    s = np.concatenate([T.pluck(hz(57), 0.8, seed=5) * 0.3, hum, T.pluck(hz(59), 0.8, seed=6) * 0.3])
    cases.append(("市電嗡嗡聲（60 Hz 倍頻）在兩個音中間", s + noise(len(s), .002), [57, 59]))

    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    nm = lambda ms: " ".join(f"{names[m % 12]}{m // 12 - 1}" for m in ms) or "（無）"
    ok_all = True
    for title, sig, want in cases:
        sig = np.concatenate([sig, np.zeros(sr // 2, np.float32)])
        old, new = detect(sig, **OLD), detect(sig)
        good = new == want or (title.startswith("音在兩個半音") and len(new) == 1)
        ok_all &= good
        print(f"{'✓' if good else '✗'} {title}")
        print(f"    修改前 {len(old):>2} 個音：{nm(old)}")
        print(f"    修改後 {len(new):>2} 個音：{nm(new)}")
    print(f"\n{'全部通過' if ok_all else '有測試沒過'}")
    return ok_all


if __name__ == "__main__":
    selftest()
