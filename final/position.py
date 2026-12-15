#!/usr/bin/env python3
"""
吉他把位推論：從一串音高（MIDI 編號）推回「每個音按在哪一弦哪一格」

問題：同一個音在吉他上通常有 2–4 個位置，光聽音高分不出來。
想法：左手是一整隻手在指板上移動，不是每個音各自亂跳。
      食指放在第 p 格時，手掌大約涵蓋 p ~ p+3 格（一指一格）；
      一段旋律通常會待在同一個把位裡，常出現的那一格就是食指（例如 12 格橫按）。

做法：Viterbi 動態規劃
  狀態    p = 食指所在的格（1 ~ 21）
  發射成本 這個音在把位 p 能不能按到、用哪根手指按 —— 食指最便宜、小指較貴、要伸展更貴
  轉移成本 換把位要移動手，移越遠越貴 → 傾向整段待在同一個把位
  每來一個新音，就把最近一段音整段重新解一次（之前的判斷也可能被後面的音修正）
"""
from __future__ import annotations

from dataclasses import dataclass

OPEN = [64, 59, 55, 50, 45, 40]      # 1 弦（高音 E4）~ 6 弦（低音 E2）的空弦 MIDI
FRETS = 24
POSITIONS = range(1, FRETS - 2)      # 食指可以放的格：1 ~ 21

# 手指成本：d = 格數 - 食指位置（參數用 7 組標準指法做網格搜尋調出來，見 selftest）
FINGER_COST = {
    0: 0.0,    # 食指（常出現的格 → 會被放在食指；同格不同弦就是橫按）
    1: 0.2,    # 中指
    2: 0.3,    # 無名指
    3: 0.4,    # 小指
    4: 0.8,    # 小指往後伸展
    -1: 0.6,   # 食指往前伸展一格
}
OPEN_COST_LOW = 0.0      # 低把位（食指 ≤ 4 格）彈空弦：很自然
OPEN_COST_HIGH = 0.6     # 高把位彈空弦：可以，但比較少見
SHIFT_COST = 2.0         # 換把位的固定成本
SHIFT_PER_FRET = 0.3     # 每多移一格的成本
GAP_DISCOUNT = 0.2       # 兩個音之間有停頓時，換把位成本打 2 折（停頓時最容易移動手）
NOTE_PRIOR = 0.03        # 每個音都稍微偏好低把位：同樣的手型能在低把位彈，就不要跑到高把位
LOW_STRETCH_BACK = 0.3   # 低把位（食指 ≤ 3 格）時食指往前伸一格很自然（例如開放把位按第 1 格）
LOW_POSITION_FLAT = 0.1  # 低把位（食指 ≤ 3 格，開放把位）四根手指一指一格，成本都一樣
HOP_COST = 0.3           # 連續兩個音「同一格、不同弦」卻不是用食指 → 手指要跳弦，加成本
                         # （反過來說：同一格在不同弦上反覆出現 → 那一格是食指橫按）
INERTIA = 0.08           # 即時用：已經判斷過的音改判到別的把位要多付的成本（避免畫面閃動）
INF = float("inf")


@dataclass
class Placement:
    midi: int
    string: int        # 1 ~ 6
    fret: int          # 0 = 空弦
    hand: int          # 食指所在的格


def candidates(midi: int):
    """這個音所有可能的 (弦, 格)"""
    return [(s + 1, midi - o) for s, o in enumerate(OPEN) if 0 <= midi - o <= FRETS]


def finger_cost(f: int, p: int) -> float:
    """在把位 p（食指在第 p 格）按第 f 格的成本"""
    if f == 0:
        c = OPEN_COST_LOW if p <= 4 else OPEN_COST_HIGH
    else:
        d = f - p
        if p <= 3 and 0 <= d <= 3:
            c = LOW_POSITION_FLAT
        elif p <= 3 and d == -1:
            c = LOW_STRETCH_BACK
        else:
            c = FINGER_COST.get(d, INF)
    return c + NOTE_PRIOR * p


def transition(a, b, gap: bool = False) -> float:
    """a、b 是 (把位, 弦, 格)：換把位成本＋同格跳弦成本"""
    (p0, s0, f0), (p1, s1, f1) = a, b
    c = 0.0
    if p0 != p1:
        c = SHIFT_COST + SHIFT_PER_FRET * abs(p1 - p0)
        if gap:
            c *= GAP_DISCOUNT
    elif f0 == f1 and f1 > 0 and s0 != s1 and f1 != p1:
        c += HOP_COST
    return c


def decode(midis: list[int], gaps: list[bool] | None = None,
           prior: list[int | None] | None = None) -> list[Placement]:
    """Viterbi：找整段成本最低的「把位＋弦＋格」序列
    gaps[i]  = True 表示第 i 個音之前有停頓
    prior[i] = 上一次判斷這個音時的食指位置（即時模式的慣性用；None 表示新音）"""
    if not midis:
        return []
    gaps = gaps or [False] * len(midis)
    prior = prior or [None] * len(midis)

    def states(i):
        out = []
        for s, f in candidates(midis[i]):
            for p in POSITIONS:
                e = finger_cost(f, p)
                if e == INF:
                    continue
                if prior[i] is not None and p != prior[i]:
                    e += INERTIA
                out.append(((p, s, f), e))
        return out

    layer = states(0)
    cost = [{st: e for st, e in layer}]
    back = [{}]
    for i in range(1, len(midis)):
        prev = cost[-1]
        cur, bk = {}, {}
        for st, e in states(i):
            q = min(prev, key=lambda q: prev[q] + transition(q, st, gaps[i]))
            cur[st] = prev[q] + transition(q, st, gaps[i]) + e
            bk[st] = q
        cost.append(cur)
        back.append(bk)
    st = min(cost[-1], key=cost[-1].get)
    path = [st]
    for i in range(len(midis) - 1, 0, -1):
        st = back[i][st]
        path.append(st)
    path.reverse()
    return [Placement(m, s, f, p) for m, (p, s, f) in zip(midis, path)]


class HandTracker:
    """即時用：保留最近 window 個音，每來一個新音就整段重新解"""

    def __init__(self, window: int = 16):
        self.window = window
        self.notes: list[int] = []
        self.gaps: list[bool] = []
        self.placements: list[Placement] = []

    def add(self, midi: int, gap: bool = False) -> list[Placement]:
        prior = [pl.hand for pl in self.placements] + [None]
        self.notes = (self.notes + [midi])[-self.window:]
        self.gaps = (self.gaps + [gap])[-self.window:]
        prior = prior[-len(self.notes):]
        self.placements = decode(self.notes, self.gaps, prior)
        return self.placements

    def reset(self):
        self.notes, self.gaps, self.placements = [], [], []


# ---------- 測試 ----------
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name_to_midi(n: str) -> int:
    pitch, octave = (n[:2], n[2:]) if n[1] == "#" else (n[:1], n[1:])
    return NAMES.index(pitch) + 12 * (int(octave) + 1)


CASES = [
    ("12 格把位（食指橫按 12 格）",
     "E5 G4 D5 C5 D5 E5 F5 E5",
     [(1, 12), (3, 12), (2, 15), (2, 13), (2, 15), (1, 12), (1, 13), (1, 12)]),
    ("開放把位 C 大調音階",
     "C3 D3 E3 F3 G3 A3 B3 C4",
     [(5, 3), (4, 0), (4, 2), (4, 3), (3, 0), (3, 2), (2, 0), (2, 1)]),
    ("5 格把位 A 小調五聲音階",
     "A2 C3 D3 E3 G3 A3 C4 D4 E4 G4 A4 C5",
     [(6, 5), (6, 8), (5, 5), (5, 7), (4, 5), (4, 7), (3, 5), (3, 7), (2, 5), (2, 8),
      (1, 5), (1, 8)]),
    ("換把位：開放把位彈完，停頓（|），移到 12 格",
     "C4 D4 E4 | E5 G4 D5 C5 E5",
     [(2, 1), (2, 3), (1, 0), (1, 12), (3, 12), (2, 15), (2, 13), (1, 12)]),
    ("開放把位 G 大調音階",
     "G2 A2 B2 C3 D3 E3 F#3 G3",
     [(6, 3), (5, 0), (5, 2), (5, 3), (4, 0), (4, 2), (4, 4), (3, 0)]),
    ("開放把位 E 小調五聲音階",
     "E2 G2 A2 B2 D3 E3 G3 A3 B3 D4 E4 G4",
     [(6, 0), (6, 3), (5, 0), (5, 2), (4, 0), (4, 2), (3, 0), (3, 2), (2, 0), (2, 3),
      (1, 0), (1, 3)]),
    ("7 格把位 G 大調音階（高音弦）",
     "D4 E4 F#4 G4 A4 B4 C5 D5",
     [(3, 7), (3, 9), (2, 7), (2, 8), (2, 10), (1, 7), (1, 8), (1, 10)]),
]


def parse(seq: str):
    """'C4 D4 | E5' → ([60, 62, 76], [False, False, True])；| 代表停頓"""
    midis, gaps, gap = [], [], False
    for tok in seq.split():
        if tok == "|":
            gap = True
            continue
        midis.append(name_to_midi(tok))
        gaps.append(gap)
        gap = False
    return midis, gaps


def selftest():
    all_ok = True
    for title, seq, expect in CASES:
        midis, gaps = parse(seq)
        got = decode(midis, gaps)
        ok = [(g.string, g.fret) for g in got] == expect
        all_ok &= ok
        print(f"{'✓' if ok else '✗'} {title}")
        names = [n for n in seq.split() if n != "|"]
        print("   " + "  ".join(f"{n}={g.string}弦{g.fret}格" for n, g in zip(names, got)))
        print("   食指位置：" + " ".join(str(g.hand) for g in got))
        if not ok:
            print("   預期：" + "  ".join(f"{s}弦{f}格" for s, f in expect))

    # 即時情況：一個音一個音進來（有慣性）。開頭幾個音資訊不足時可能先猜低把位，
    # 只要後面的音出現後能修正回標準指法就算通過；另外列出「當下顯示」和標準指法不同的音數
    print("\n即時逐音輸入（最後結果是否修正為標準指法；括號內為過程中暫時猜錯的音數）")
    for title, seq, expect in CASES:
        midis, gaps = parse(seq)
        tr = HandTracker()
        shown = []
        for m, g in zip(midis, gaps):
            pl = tr.add(m, g)
            shown.append((pl[-1].string, pl[-1].fret))
        final = [(p.string, p.fret) for p in tr.placements]
        ok = final == expect
        all_ok &= ok
        early = sum(a != b for a, b in zip(shown, expect))
        print(f"  {'✓' if ok else '✗'} {title}（{early}）"
              + ("" if ok else f"\n     最後結果 {final}"))
    print(f"\n{'全部通過' if all_ok else '有測試沒過'}（{len(CASES)} 組）")
    return all_ok


if __name__ == "__main__":
    selftest()
