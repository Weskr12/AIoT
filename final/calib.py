#!/usr/bin/env python3
"""
延遲校正：用節拍器對齊麥克風的延遲

為什麼需要：網頁發出拍點聲 → 喇叭 → 空氣 → 麥克風 → 音效卡緩衝 → Python，中間有延遲（Windows 上常見 50–200 ms）。
           延遲沒對好，彈得再準，譜上的音也會整體晚一格。
做法：節拍器打 8 下（100 BPM），Python 在收到的聲音裡找出每一下「突然變大」的瞬間（瞬態），
      和預期的拍點時間比對，取中位數當作延遲。
  模式 1「讓麥克風聽節拍器」：用喇叭時，直接抓拍點聲（最客觀，量到的就是系統延遲）
  模式 2「跟著拍子撥弦／拍手」：戴耳機時麥克風聽不到拍點，改用你撥弦／拍手的時間
瞬態偵測：一階差分（強調高頻）後，每 128 點（約 3 ms）算一次能量，比前面約 25 ms 的平均高 8 dB 以上就算一個瞬態。
"""
from __future__ import annotations

import numpy as np

SUB = 128                 # 每格 128 點（44.1 kHz 時約 2.9 ms）
RISE_DB = 8.0             # 比前面的平均高這麼多 dB 才算瞬態（比較 10/8/6 dB 後選 8）
REFRACTORY = 0.08         # 兩個瞬態至少相隔 80 ms
SEARCH = (-0.15, 0.60)    # 在預期拍點前 150 ms 到後 600 ms 之間找


class TransientDetector:
    def __init__(self, sr: int):
        self.sr = sr
        self.prev_sample = 0.0
        self.hist: list[float] = []          # 最近幾格的能量（log10）
        self.last_t = -1.0

    def push(self, block: np.ndarray, t_end: float) -> list[float]:
        """送入一個音訊區塊（t_end＝區塊最後一個樣本的時間），回傳區塊裡偵測到的瞬態時間"""
        x = np.diff(block.astype(np.float64), prepend=self.prev_sample)
        self.prev_sample = float(block[-1])
        n = len(x) // SUB
        e = np.log10(np.add.reduceat(x[:n * SUB] ** 2, np.arange(0, n * SUB, SUB)) + 1e-14)
        t_start = t_end - len(block) / self.sr
        out = []
        for i, v in enumerate(e):
            if len(self.hist) >= 4:
                base = float(np.mean(self.hist[-8:]))
                t = t_start + i * SUB / self.sr
                if v - base >= RISE_DB / 10 and v > -9 and t - self.last_t >= REFRACTORY:
                    out.append(t)
                    self.last_t = t
            self.hist = (self.hist + [float(v)])[-16:]
        return out


class LatencyCalibrator:
    def __init__(self, sr: int):
        self.sr = sr
        self.td = TransientDetector(sr)
        self.active = False
        self.result: dict | None = None
        self.mode = "speaker"

    def start(self, t0: float, step: float, n: int, mode: str = "speaker"):
        """t0＝第一拍「假設沒有延遲」時的音訊時間；step＝每拍幾秒；n＝幾拍"""
        self.t0, self.step, self.n, self.mode = t0, step, n, mode
        self.onsets: list[float] = []
        self.active = True
        self.result = None

    def push(self, block: np.ndarray, t_end: float) -> dict | None:
        """每個音訊區塊呼叫一次；量完時回傳結果"""
        ts = self.td.push(block, t_end)
        if not self.active:
            return None
        self.onsets += [t for t in ts if t >= self.t0 + SEARCH[0]]
        if t_end < self.t0 + (self.n - 1) * self.step + SEARCH[1]:
            return None
        self.active = False
        self.result = self.evaluate()
        return self.result

    def evaluate(self) -> dict:
        offs = []
        on = np.array(self.onsets)
        for k in range(self.n):
            e = self.t0 + k * self.step
            cand = on[(on >= e + SEARCH[0]) & (on <= e + SEARCH[1])] if len(on) else np.array([])
            if len(cand):
                offs.append(float(cand[0] - e))           # 取預期拍點之後第一個瞬態
        need = max(4, self.n // 2)
        if len(offs) < need:
            hint = ("沒聽到節拍器的聲音：把喇叭音量調大、麥克風靠近喇叭，或改用「跟著拍子撥弦」模式"
                    if self.mode == "speaker" else "沒偵測到夠多的撥弦／拍手：每一拍都撥一下，聲音大一點")
            return {"ok": False, "found": len(offs), "need": need, "msg": hint}
        offs = np.array(offs)
        med = float(np.median(offs))
        spread = float(np.median(np.abs(offs - med)))       # 中位數絕對偏差（越小越穩定）
        good = spread <= (0.012 if self.mode == "speaker" else 0.040)
        if not good:
            # 每一拍量到的時間差很不一致 → 多半是收到了別的聲音（說話、彈琴、敲擊），結果不可靠，不套用
            return {"ok": False, "latency_ms": round(med * 1000), "spread_ms": round(spread * 1000, 1),
                    "found": len(offs), "n": self.n,
                    "msg": f"每一拍量到的時間差很不一致（±{spread * 1000:.0f} ms），可能收到了其他聲音，"
                           f"沒有套用；請在安靜的環境再測一次"
                           + ("" if self.mode == "speaker" else "，並盡量每一拍準確地撥")}
        return {"ok": True, "latency_ms": round(med * 1000), "spread_ms": round(spread * 1000, 1),
                "found": len(offs), "n": self.n,
                "msg": f"量到延遲 {med * 1000:.0f} ms（{len(offs)}/{self.n} 拍，誤差 ±{spread * 1000:.0f} ms）"}


# ---------- 測試 ----------
def selftest():
    import tuner as T
    sr = T.SR
    ok_all = True

    def click(rng):
        n = int(0.03 * sr)
        x = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.004 * sr))
        # 喇叭＋麥克風：模擬成帶通（筆電喇叭低頻出不來）
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, 1 / sr)
        X[(f < 800) | (f > 6000)] *= 0.05
        return np.fft.irfft(X, n).astype(np.float32)

    def run(latency, mode, seed, level=0.08, guitar=True, jitter=0.0, missing=()):
        rng = np.random.default_rng(seed)
        bpm, n, t0 = 100, 8, 0.6
        step = 60 / bpm
        sig = np.zeros(int(sr * (t0 + n * step + 1.5)), np.float32)
        if guitar:      # 背景有吉他在響（校正時手沒有完全止住弦）
            p = T.pluck(110.0, len(sig) / sr, seed=3) * 0.15
            sig += p[:len(sig)]
        for k in range(n):
            if k in missing:
                continue
            t = t0 + k * step + latency + rng.uniform(-jitter, jitter)
            if mode == "speaker":
                c = click(rng) * level / 0.08 * 0.3
            else:       # 跟著拍子撥弦
                c = T.pluck(440 * 2 ** ((int(rng.integers(55, 70)) - 69) / 12), 0.5, seed=k) * 0.3
            i = int(t * sr)
            sig[i:i + len(c)] += c[:len(sig) - i]
        sig += (0.002 * rng.standard_normal(len(sig))).astype(np.float32)
        cal = LatencyCalibrator(sr)
        cal.start(t0, step, n, mode)
        res = None
        for i in range(0, len(sig) - T.HOP, T.HOP):
            r = cal.push(sig[i:i + T.HOP], (i + T.HOP) / sr)
            if r is not None:
                res = r
        return res

    print("模式 1：讓麥克風聽節拍器（喇叭）")
    for lat in (0.030, 0.085, 0.137, 0.210, 0.350):
        r = run(lat, "speaker", seed=int(lat * 1000))
        err = r["latency_ms"] - lat * 1000 if r and r["ok"] else None
        ok = err is not None and abs(err) <= 5
        ok_all &= ok
        print(f"  {'✓' if ok else '✗'} 實際延遲 {lat * 1000:.0f} ms → {r['msg'] if r else '沒有結果'}"
              + (f"（差 {err:+.0f} ms）" if err is not None else ""))
    r = run(0.12, "speaker", seed=9, level=0.02)
    ok = r["ok"] and abs(r["latency_ms"] - 120) <= 5
    ok_all &= ok
    print(f"  {'✓' if ok else '✗'} 喇叭很小聲（實際 120 ms）→ {r['msg']}")
    r = run(0.12, "speaker", seed=10, missing=(1, 4, 6))
    ok = r["ok"] and abs(r["latency_ms"] - 120) <= 5
    ok_all &= ok
    print(f"  {'✓' if ok else '✗'} 有 3 拍沒收到（實際 120 ms）→ {r['msg']}")
    r = run(0.12, "speaker", seed=11, level=0.0)
    ok = not r["ok"]
    ok_all &= ok
    print(f"  {'✓' if ok else '✗'} 完全聽不到節拍器 → {r['msg']}")

    rng2 = np.random.default_rng(5)
    noisy = run(0.12, "speaker", seed=12, level=0.0)
    # 聽不到節拍器，但背景有不照拍子的撥弦聲（像有人在旁邊彈琴）
    cal = LatencyCalibrator(sr)
    cal.start(0.6, 0.6, 8, "speaker")
    sig = (0.002 * rng2.standard_normal(int(sr * 7))).astype(np.float32)
    for t in np.cumsum(rng2.uniform(0.25, 0.55, 14)) + 0.3:
        p = T.pluck(440 * 2 ** ((int(rng2.integers(50, 72)) - 69) / 12), 0.6, seed=int(t * 100)) * 0.3
        i = int(t * sr)
        sig[i:i + len(p)] += p[:len(sig) - i]
    res = None
    for i in range(0, len(sig) - T.HOP, T.HOP):
        res = cal.push(sig[i:i + T.HOP], (i + T.HOP) / sr) or res
    ok = res is not None and not res["ok"]
    ok_all &= ok
    print(f"  {'✓' if ok else '✗'} 聽不到節拍器、旁邊有人不照拍子彈琴 → 不套用：{res['msg'] if res else '沒有結果'}")

    print("模式 2：跟著拍子撥弦（人為誤差 ±25 ms）")
    for lat in (0.060, 0.150):
        r = run(lat, "pluck", seed=int(lat * 1000) + 1, jitter=0.025, guitar=False)
        err = r["latency_ms"] - lat * 1000 if r and r["ok"] else None
        ok = err is not None and abs(err) <= 20
        ok_all &= ok
        print(f"  {'✓' if ok else '✗'} 實際延遲 {lat * 1000:.0f} ms → {r['msg'] if r else '沒有結果'}"
              + (f"（差 {err:+.0f} ms）" if err is not None else ""))
    print(f"\n{'全部通過' if ok_all else '有測試沒過'}")
    return ok_all


if __name__ == "__main__":
    selftest()
