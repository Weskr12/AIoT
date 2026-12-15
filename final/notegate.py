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

HARMONICS = (12, 19, 24)        # 2 倍、3 倍、4 倍頻 相對於基頻的半音數


class NoteGate:
    def __init__(self, confirm_frames: int = 2, outlier_semitones: int = 12,
                 outlier_frames: int = 6, context: int = 5,
                 lowest: int = 40, highest: int = 88):
        self.confirm_frames = confirm_frames        # 一般的新音：連續幾幀才確認
        self.outlier_semitones = outlier_semitones  # 0 = 關閉抗干擾
        self.outlier_frames = outlier_frames        # 離群高音：連續幾幀才確認
        self.context = context                      # 用最近幾個音當比較基準
        self.lowest, self.highest = lowest, highest # 吉他音域 E2(40) ~ E6(88)；範圍外的音不算數
        self.recent: list[int] = []
        self.cur: int | None = None                 # 目前確認的音
        self.pend: int | None = None                # 候選新音
        self.count = 0
        self.ignored: list[int] = []                # 被忽略的離群音（給畫面顯示）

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

    def step(self, m: int | None, live: bool) -> int | None:
        """每一幀呼叫一次。m＝這幀的音（MIDI），live＝這幀有沒有真的抓到音高。
        確認了新音就回傳它，否則回傳 None"""
        if m is None:                     # 靜音
            self._drop_pending()
            self.cur = None
            return None
        if not (self.lowest <= m <= self.highest):   # 超出吉他音域：不算數
            live = False
        if not live or m == self.cur:     # 保留顯示中，或還是同一個音
            if m == self.cur:
                self._drop_pending()
            return None
        if m != self.pend:
            self._drop_pending()
            self.pend = m
        self.count += 1
        need = self.outlier_frames if self.is_outlier(m) else self.confirm_frames
        if self.count >= need:
            self.cur, self.pend, self.count = m, None, 0
            self.recent = (self.recent + [m])[-self.context:]
            return m
        return None

    def reject(self):
        """這一幀被判定為雜音（例如敲到琴體）→ 候選音作廢，要重新累積"""
        self.pend, self.count = None, 0

    def new_phrase(self):
        """新的一段樂句：比較基準重新開始"""
        self.recent = []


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
