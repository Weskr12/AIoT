#!/usr/bin/env python3
"""
節奏量化：跟著節拍器，把每個音對齊到格子上，算出時值，寫成譜

做法（照節拍器「取樣」）：
  格子    一拍分成 sub/4 格（sub＝4、8、16：最小單位是 4 分、8 分、16 分音符），4/4 拍一小節 sub 格
  新音    撥弦時間對齊到最近的格子
  持續    某一格沒有新的撥弦、也沒有換音 → 上一個音還按著，時值延長
  休止    音放開了（聲音掉到很小）→ 從放開那一格到下一個音之間是休止符
  輸出    ABC 記譜（abcjs 可以畫成五線譜）：跨小節的音用連結線，時值拆成標準音符（含附點）
"""
from __future__ import annotations

from dataclasses import dataclass, field

NAMES = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"]
LETTER = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]


@dataclass
class QNote:
    q: int                       # 開始的格子
    midi: int
    end_q: int | None = None     # 放開的格子（None＝還按著，或接到下一個音）
    string: int | None = None
    fret: int | None = None
    offset_ms: float = 0.0       # 實際撥弦時間和格子差多少（正＝晚了）


@dataclass
class Quantizer:
    bpm: float = 80.0
    sub: int = 8                 # 4、8、16
    beats: int = 4               # 每小節幾拍（拍號 beats/4）
    t0: float = 0.0              # 第 0 格的時間（秒，和偵測器的時間同一個基準）
    notes: list[QNote] = field(default_factory=list)
    running: bool = False
    version: int = 0             # 譜有變動就 +1（網頁只在變動時重畫）

    @property
    def step(self) -> float:
        """一格幾秒"""
        return 60.0 / self.bpm * 4 / self.sub

    @property
    def per_bar(self) -> int:
        return self.sub * self.beats // 4

    def start(self, t0: float, bpm: float, sub: int, beats: int = 4):
        self.t0, self.bpm, self.sub, self.beats = t0, bpm, sub, beats
        self.notes, self.running = [], True
        self.version += 1

    def stop(self):
        self.running = False
        self.version += 1

    def slot(self, t: float) -> int:
        return int(round((t - self.t0) / self.step))

    def on_note(self, t: float, midi: int, string=None, fret=None):
        """撥了一個新音（t＝撥弦時間）"""
        if not self.running:
            return
        q = self.slot(t)
        if q < 0:                                     # 預備拍期間的音不記
            return
        off = (t - (self.t0 + q * self.step)) * 1000
        if self.notes and self.notes[-1].q >= q:      # 和上一個音落在同一格 → 後面的取代前面的
            if self.notes[-1].q == q:
                self.notes.pop()
            else:
                q = self.notes[-1].q + 1
        self.notes.append(QNote(q, midi, None, string, fret, off))
        self.version += 1

    def update_last_position(self, string, fret):
        """把位推論修正了最後一個音的位置"""
        if self.notes and (self.notes[-1].string, self.notes[-1].fret) != (string, fret):
            self.notes[-1].string, self.notes[-1].fret = string, fret

    def on_release(self, t: float):
        """目前的音放開了"""
        if not self.running or not self.notes or self.notes[-1].end_q is not None:
            return
        q = max(self.slot(t), self.notes[-1].q + 1)
        self.notes[-1].end_q = q
        self.version += 1

    def recalibrate(self, n: int = 8) -> float | None:
        """用最近 n 個音的平均偏差修正格子的起點（延遲校正）；回傳修正了幾 ms"""
        offs = sorted(x.offset_ms for x in self.notes[-n:])
        if len(offs) < 3:
            return None
        med = offs[len(offs) // 2]
        self.t0 += med / 1000
        for x in self.notes:
            x.offset_ms -= med
        self.version += 1
        return med

    # ---------- 時值 ----------
    def events(self, now_q: int | None = None):
        """整理成 (開始格, 格數, midi 或 None＝休止) 的序列"""
        return [(a, b, c) for a, b, c, _ in self._events_ix(now_q)]

    def _events_ix(self, now_q: int | None = None):
        """同 events()，另外附上音符在 self.notes 裡的編號（休止符是 None）"""
        out, cursor = [], 0
        for i, n in enumerate(self.notes):
            if n.q > cursor:
                out.append((cursor, n.q - cursor, None, None))
            nxt = self.notes[i + 1].q if i + 1 < len(self.notes) else None
            if n.end_q is not None:
                end = n.end_q if nxt is None else min(n.end_q, nxt)
            elif nxt is not None:
                end = nxt                              # 沒有放開 → 一直按到下一個音
            else:
                end = max(now_q if now_q is not None else n.q + 1, n.q + 1)   # 還在響
            end = max(end, n.q + 1)
            out.append((n.q, end - n.q, n.midi, i))
            if nxt is not None and end < nxt:
                out.append((end, nxt - end, None, None))
                end = nxt
            cursor = end
        return out

    # ---------- ABC 記譜 ----------
    def _lengths(self):
        """一小節內可以用的標準時值（以格為單位）：全、附點二分、二分、附點四分、四分、附點八分、八分、十六分…"""
        whole = self.sub                             # 一個全音符幾格
        cands = [whole, whole * 3 // 4, whole // 2, whole * 3 // 8, whole // 4,
                 whole * 3 // 16, whole // 8, whole // 16]
        return sorted({c for c in cands if c >= 1}, reverse=True)

    def _split(self, d: int):
        """把 d 格拆成標準時值（貪婪法），例如 5 格（16 分）→ 4＋1"""
        out = []
        for c in self._lengths():
            while d >= c:
                out.append(c)
                d -= c
        return out

    @staticmethod
    def _pitch(midi: int, bar_acc: dict) -> str:
        """MIDI → ABC 音名（吉他記譜：比實際音高高八度，用高音譜號）；同小節內處理還原記號"""
        w = midi + 12                                 # 吉他譜寫高八度
        name, letter, octave = NAMES[w % 12], LETTER[w % 12], w // 12 - 1
        key = (letter, octave)
        sharp = name.startswith("^")
        prefix = ""
        if sharp:
            prefix = "" if bar_acc.get(key) == "^" else "^"
            bar_acc[key] = "^"
        elif bar_acc.get(key) == "^":
            prefix = "="                              # 這小節前面升過 → 要寫還原記號
            bar_acc[key] = "="
        if octave >= 5:
            s = letter.lower() + "'" * (octave - 5)
        else:
            s = letter + "," * (4 - octave)
        return prefix + s

    def abc(self, now_q: int | None = None, title: str = "") -> str:
        """ABC 記譜。同時在 self.play 留下回放用的清單：譜上每一個音符／休止符記號依序一筆
        [開始格, 格數, midi（休止符 -1）, 是否是連結線後半（1＝接續前一個記號，不重新撥弦）, 弦, 格]"""
        evs = self._events_ix(now_q)
        per_bar = self.per_bar
        tokens, pos, bar_acc = [], 0, {}
        self.play = []
        for start, dur, midi, ix in evs:
            remaining = dur
            first = True
            n = self.notes[ix] if ix is not None else None
            while remaining > 0:
                room = per_bar - pos % per_bar
                d = min(remaining, room)
                parts = self._split(d)
                for j, c in enumerate(parts):
                    self.play.append([pos + sum(parts[:j]), c, -1 if midi is None else midi,
                                      0 if (first or midi is None) else 1,
                                      n.string if n else None, n.fret if n else None])
                    first = False
                    if midi is None:
                        tok = "z" + (str(c) if c != 1 else "")
                    else:
                        tok = self._pitch(midi, bar_acc) + (str(c) if c != 1 else "")
                        if j < len(parts) - 1 or remaining - d > 0:
                            tok += "-"                # 連結線：同一個音延續
                    tokens.append(tok)
                pos += d
                remaining -= d
                if pos % per_bar == 0:
                    tokens.append("|")
                    bar_acc = {}
                    if (pos // per_bar) % 4 == 0:
                        tokens.append("\n")          # 每 4 小節換一行
        body = " ".join(tokens).replace(" \n ", "\n").replace(" \n", "\n").strip() or "z" + str(per_bar)
        return "\n".join([
            "X:1",
            f"T:{title}" if title else "T:",
            f"M:{self.beats}/4",
            f"L:1/{self.sub}",
            f"Q:1/4={int(round(self.bpm))}",
            "K:C clef=treble",
            body,
        ])


# ---------- 測試：模擬有人為誤差的演奏，跑完整的偵測流程 ----------
def selftest():
    import numpy as np
    import tuner as T
    from detector import NoteDetector, hz

    sr = T.SR
    ok_all = True

    def perform(score, bpm, sub, jitter_ms, seed, staccato=()):
        """score：[(midi 或 None, 格數)]；依節拍演奏，每個音的撥弦時間加上隨機誤差"""
        rng = np.random.default_rng(seed)
        step = 60 / bpm * 4 / sub
        t0 = 0.5
        total = sum(d for _, d in score) * step + t0 + 1.5
        sig = np.zeros(int(sr * total), np.float32)
        q = 0
        for k, (m, d) in enumerate(score):
            if m is not None:
                t = t0 + q * step + rng.uniform(-jitter_ms, jitter_ms) / 1000
                length = d * step * (0.5 if k in staccato else 1.0)
                p = T.pluck(hz(m), length + 0.05, seed=m + k) * 0.3
                if k in staccato:                     # 斷奏：提早止音
                    p[-int(0.05 * sr):] *= np.linspace(1, 0, int(0.05 * sr))
                i = int(t * sr)
                L = min(len(p), len(sig) - i)
                sig[i:i + L] = p[:L]
                if k in staccato:
                    sig[i + L:int((t0 + (q + d) * step) * sr)] = 0
            q += d
        sig += (0.002 * rng.standard_normal(len(sig))).astype(np.float32)
        return sig, t0

    def transcribe(sig, t0, bpm, sub):
        d = NoteDetector()
        qz = Quantizer()
        qz.start(t0, bpm, sub)
        for i in range(0, len(sig) - T.HOP, T.HOP):
            fr = d.push(sig[i:i + T.HOP])
            if fr.new is not None:
                qz.on_note(fr.onset_time, fr.new)
            if fr.released:
                qz.on_release(fr.release_time if fr.release_time is not None else fr.t)
        return qz

    nm = lambda m: "休" if m is None else ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][m % 12] + str(m // 12 - 1)

    def check(title, score, bpm, sub, jitter, seed=0, staccato=()):
        nonlocal ok_all
        sig, t0 = perform(score, bpm, sub, jitter, seed, staccato)
        qz = transcribe(sig, t0, bpm, sub)
        want, q = [], 0
        for k, (m, d) in enumerate(score):
            if k in staccato and m is not None:           # 斷奏：實際只響一半，後面是休止
                h = max(1, d // 2)
                want.append((q, h, m))
                want.append((q + h, d - h, None))
            elif want and m is None and want[-1][2] is None:
                want[-1] = (want[-1][0], want[-1][1] + d, None)
            else:
                want.append((q, d, m))
            if len(want) >= 2 and want[-1][2] is None and want[-2][2] is None:
                want[-2:] = [(want[-2][0], want[-2][1] + want[-1][1], None)]
            q += d
        got = qz.events()
        # 最後一個音的長度取決於聲音何時消失，不列入比對
        ok = got[:-1] == want[:len(got) - 1] and len(got) >= len(want) - 1 and got[-1][2] == want[-1][2] \
            if got else False
        ok_all &= ok
        offs = [abs(n.offset_ms) for n in qz.notes]
        print(f"{'✓' if ok else '✗'} {title}（{bpm} BPM、最小 {sub} 分音符、人為誤差 ±{jitter} ms）"
              f"　偏差平均 {np.mean(offs):.0f} ms、最大 {np.max(offs):.0f} ms")
        if not ok:
            print("    應該：", " ".join(f"{nm(m)}×{d}" for _, d, m in want))
            print("    得到：", " ".join(f"{nm(m)}×{d}" for _, d, m in got))
        return qz

    # 1) 小星星（四分、二分）
    star = [(60, 2), (60, 2), (67, 2), (67, 2), (69, 2), (69, 2), (67, 4),
            (65, 2), (65, 2), (64, 2), (64, 2), (62, 2), (62, 2), (60, 4)]
    qz = check("小星星", star, 90, 8, 40)
    # 2) 混合時值：四分、八分、附點四分、二分，還有休止符
    mix = [(64, 2), (62, 1), (60, 1), (62, 3), (64, 1), (64, 2), (None, 2),
           (67, 4), (65, 2), (64, 1), (62, 1), (60, 8)]
    check("混合時值＋休止符", mix, 100, 8, 40, seed=1, staccato=(5,))
    # 3) 16 分音符
    six = [(57, 1), (59, 1), (60, 1), (62, 1), (64, 2), (62, 2), (60, 4), (59, 2), (57, 2), (55, 4), (57, 8)]
    check("16 分音符樂句", six, 80, 16, 25, seed=2)
    # 3.5) 斷奏：每個音只響一半就用手止音 → 譜上要出現休止符
    stac = [(60, 2), (62, 2), (64, 2), (65, 2), (67, 4), (65, 2), (64, 2), (62, 2), (60, 2)]
    check("斷奏（每個音響一半就止音）", stac, 100, 8, 30, seed=4, staccato=tuple(range(len(stac) - 1)))
    # 4) 跨小節的長音（連結線）
    tie = [(60, 6), (62, 4), (64, 6), (65, 8), (67, 8)]
    check("跨小節的長音", tie, 120, 8, 30, seed=3)

    # 回放清單要和譜上的記號一一對應（網頁靠順序把正在播的記號標顏色）
    import re
    q2 = Quantizer()
    q2.start(0, 120, 8)
    for t, m in [(0.0, 60), (0.75, 62), (1.0, 64), (2.5, 65), (4.5, 67)]:    # 含附點、休止、跨小節
        q2.on_note(t + 0.001, m)
    q2.on_release(5.0)
    body = q2.abc().split("\n", 6)[6]
    marks = re.findall(r"[=^]*[A-Ga-gz][,']*\d*", body)
    ok = len(marks) == len(q2.play) and all((m.startswith("z")) == (p[2] == -1) for m, p in zip(marks, q2.play))
    ok_all &= ok
    print(f"{'✓' if ok else '✗'} 回放清單和譜上的記號一一對應（{len(q2.play)} 個記號）：{body.replace(chr(10), ' ')}")

    print("\n小星星的 ABC 記譜：")
    print(qz.abc())
    print(f"\n{'全部通過' if ok_all else '有測試沒過'}")
    return ok_all


if __name__ == "__main__":
    selftest()
