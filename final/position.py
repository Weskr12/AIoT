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
ANCHOR_COST = 0.5        # 滑鼠鎖定食指位置後，每個音離開那個把位要多付的成本（彈不到的音仍會去別處）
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
           prior: list[int | None] | None = None,
           fixed: list[tuple | None] | None = None,
           start_hand: int | None = None,
           anchor: int | None = None) -> list[Placement]:
    """Viterbi：找整段成本最低的「把位＋弦＋格」序列
    gaps[i]    = True 表示第 i 個音之前有停頓
    prior[i]   = 上一次判斷這個音時的食指位置（即時模式的慣性用；None 表示新音）
    fixed[i]   = 使用者用滑鼠指定的 (弦, 格, 食指位置)；這個音只能在那裡（None 表示不限制）
                 點的那一格視為食指位置（空弦則不限制手的位置）
    start_hand = 使用者指定的起始把位（食指在第幾格）；第一個音從這裡「移過去」要付換把位成本
    anchor     = 使用者鎖定的食指位置；每個音不在這個把位都要多付 ANCHOR_COST"""
    if not midis:
        return []
    gaps = gaps or [False] * len(midis)
    prior = prior or [None] * len(midis)
    fixed = fixed or [None] * len(midis)

    def states(i):
        out = []
        for s, f in candidates(midis[i]):
            if fixed[i] is not None and (s, f) != tuple(fixed[i][:2]):
                continue                                  # 使用者指定了位置 → 只留那個
            for p in POSITIONS:
                if fixed[i] is not None and fixed[i][2] is not None and p != fixed[i][2]:
                    continue                              # 點的那一格＝食指
                e = finger_cost(f, p)
                if e == INF:
                    continue
                if prior[i] is not None and p != prior[i] and fixed[i] is None:
                    e += INERTIA
                if anchor is not None and p != anchor:
                    e += ANCHOR_COST
                out.append(((p, s, f), e))
        if not out and fixed[i] is not None:              # 指定的位置不合法 → 當作沒指定
            fixed[i] = None
            return states(i)
        return out

    keep = [i for i in range(len(midis)) if candidates(midis[i])]
    if len(keep) < len(midis):                            # 彈不出來的音不參與推論
        sub = decode([midis[i] for i in keep], [gaps[i] for i in keep],
                     [prior[i] for i in keep], [fixed[i] for i in keep], start_hand, anchor)
        return sub
    fixed = list(fixed)
    layer = states(0)
    if start_hand is not None:                            # 從指定的起始把位移過去
        layer = [(st, e + transition((start_hand, 0, 0), st)) for st, e in layer]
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
        self.fixed: list[tuple | None] = []
        self.placements: list[Placement] = []
        self.done: list[Placement] = []      # 滑出視窗的音（把位已定案，TAB 還要顯示）
        self.start_hand: int | None = None
        self.anchor: int | None = None     # 滑鼠鎖定的食指位置（換樂句也保留，由外部決定何時解除）

    def _decode(self, prior):
        self.placements = decode(self.notes, self.gaps, prior, self.fixed, self.start_hand,
                                 self.anchor)
        return self.placements

    def add(self, midi: int, gap: bool = False) -> list[Placement]:
        if not candidates(midi):                          # 超出吉他音域（例如比 E2 低）→ 忽略
            return self.placements
        prior = [pl.hand for pl in self.placements] + [None]
        self.notes.append(midi)
        self.gaps.append(gap)
        self.fixed.append(None)
        if len(self.notes) > self.window:                 # 視窗滑動：被移出的音的把位變成新的起點
            self.start_hand = self.placements[0].hand
            self.done.append(self.placements[0])          # 移出視窗的音保留下來，TAB 才不會掉音
            self.notes, self.gaps, self.fixed = (x[-self.window:] for x in
                                                 (self.notes, self.gaps, self.fixed))
            prior = prior[-self.window:]
        return self._decode(prior)

    def pin_last(self, string: int, fret: int) -> bool:
        """滑鼠指定「目前這個音」在 (弦, 格)；不是這個音能彈的位置就回傳 False"""
        if not self.notes or (string, fret) not in candidates(self.notes[-1]):
            return False
        self.fixed[-1] = (string, fret, max(1, min(fret, POSITIONS[-1])) if fret > 0 else None)
        self._decode([pl.hand for pl in self.placements])
        return True

    def set_start(self, hand: int):
        """滑鼠指定下一段樂句的起始把位（食指在第幾格）"""
        self.reset()
        self.start_hand = max(1, min(hand, POSITIONS[-1]))

    def set_anchor(self, hand: int | None):
        """滑鼠鎖定食指位置（None＝解除）；已經彈過的音也依新的鎖定重新推論"""
        self.anchor = None if hand is None else max(1, min(hand, POSITIONS[-1]))
        if self.notes:
            self._decode([pl.hand for pl in self.placements])

    def phrase(self) -> list[Placement]:
        """這段樂句的全部音（已滑出視窗的＋視窗內的），給 TAB 顯示用"""
        return self.done + self.placements

    def reset(self):
        """新的一段樂句：清掉音符與起始把位，但保留滑鼠鎖定（anchor）"""
        self.notes, self.gaps, self.fixed, self.placements, self.done = [], [], [], [], []
        self.start_hand = None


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
    # 防呆：超出吉他音域的音
    tr = HandTracker()
    tr.add(name_to_midi("C4"))
    for m in (38, 37, 95):                                 # D2、C#2（比 E2 低）、B6（比 24 格高）
        tr.add(m)
    ok = len(tr.notes) == 1 and decode([38, 60]) and len(decode([38, 60])) == 1
    all_ok &= bool(ok)
    print(f"\n  {'✓' if ok else '✗'} 超出吉他音域的音（D2、C#2、B6）會被忽略，不會當掉")

    # 滑鼠功能
    print("\n滑鼠指定：")
    seq, expect = "D4 E4 F#4 G4 A4 B4 C5 D5", CASES[6][2]
    tr = HandTracker()
    tr.set_start(7)
    shown = [tuple((pl := tr.add(m))[-1].__dict__[k] for k in ("string", "fret"))
             for m in parse(seq)[0]]
    ok = shown == expect
    all_ok &= ok
    print(f"  {'✓' if ok else '✗'} 先點第 7 格設定起始把位，再彈 G 大調音階 → 每一步都在 7 格把位"
          + ("" if ok else f"：{shown}"))

    seq, expect = CASES[2][1], CASES[2][2]
    tr = HandTracker()
    midis, gaps = parse(seq)
    tr.add(midis[0])
    before = (tr.placements[-1].string, tr.placements[-1].fret)
    tr.pin_last(6, 5)
    shown = [(6, 5)] + [(lambda pl: (pl[-1].string, pl[-1].fret))(tr.add(m)) for m in midis[1:]]
    ok = shown == expect
    all_ok &= ok
    print(f"  {'✓' if ok else '✗'} A 小調五聲：第一個音 A2 原本猜 {before[0]} 弦 {before[1]} 格，"
          f"點 6 弦 5 格固定後 → 後面每一步都在 5 格把位" + ("" if ok else f"：{shown}"))

    tr = HandTracker()
    tr.add(name_to_midi("C5"))
    ok = not tr.pin_last(1, 3)
    all_ok &= ok
    print(f"  {'✓' if ok else '✗'} 點到這個音彈不出來的位置 → 不接受")

    # 食指鎖定
    print("\n食指鎖定：")
    def play(tr, seq):
        out = []
        for m, g in zip(*parse(seq)):
            pl = tr.add(m, g)
            out.append((pl[-1].string, pl[-1].fret))
        return out
    tr = HandTracker()
    tr.set_anchor(5)
    a = play(tr, CASES[2][1])
    tr.reset()                                              # 換一段樂句
    b = play(tr, "C4 D4 E4 G4 A4")
    ok = a == CASES[2][2] and b == [(3, 5), (3, 7), (2, 5), (2, 8), (1, 5)]
    all_ok &= ok
    print(f"  {'✓' if ok else '✗'} 鎖定第 5 格：A 小調五聲每一步都在 5 格；換一段樂句後 C4 D4 E4 G4 A4 仍在 5 格"
          + ("" if ok else f"\n     {a}\n     {b}"))
    tr = HandTracker()
    tr.set_anchor(5)
    c = play(tr, "A4 C5 E5 G5")                             # E5、G5 在 5 格把位彈不到
    ok = c[0] == (1, 5) and c[1] == (1, 8) and all(f >= 9 for _, f in c[2:])
    all_ok &= ok
    print(f"  {'✓' if ok else '✗'} 鎖定第 5 格時，5 格把位彈不到的音（E5、G5）仍會判到別處：{c}")
    tr.set_anchor(None)
    tr.reset()
    d = play(tr, CASES[1][1])
    ok = d == CASES[1][2]
    all_ok &= ok
    print(f"  {'✓' if ok else '✗'} 解除鎖定後恢復正常判斷（開放把位 C 大調）")

    print(f"\n{'全部通過' if all_ok else '有測試沒過'}")
    return all_ok


if __name__ == "__main__":
    selftest()
