#!/usr/bin/env python3
"""
錄製：把一段彈奏的「聲音＋畫面＋樂譜」存起來，之後可以選檔回放

每次錄製存成 recordings/<日期_時間>/ 一個資料夾：
  audio.wav      麥克風收到的原始聲音（16-bit、44.1 kHz、單聲道）
  session.json   畫面快照（約每 0.1 秒一筆：音名、指板位置、左手框、TAB、音準指針…）、每個新音的時間、樂譜資料
  meta.json      清單用的摘要（名稱、時間、長度、音數…）
  score.abc      樂譜（ABC 記譜；有開節拍器才有）
  score.svg      樂譜圖（網頁畫好後送來存；有開節拍器才有）
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import wave

import numpy as np

SNAP_KEYS = ("state", "name", "sol", "f", "cents", "pos", "cands", "hand", "anchor", "anchor_left",
             "start_hand", "rms", "knocks")
ID_RE = re.compile(r"^\d{8}_\d{6}(_\d+)?$")


class Recorder:
    def __init__(self, root: str, sr: int):
        self.root = root
        self.sr = sr
        self.cur: dict | None = None

    @property
    def active(self) -> bool:
        return self.cur is not None

    def start(self, t_audio: float, name: str = "") -> str:
        os.makedirs(self.root, exist_ok=True)
        rid = time.strftime("%Y%m%d_%H%M%S")
        k = 1
        while os.path.exists(os.path.join(self.root, rid if k == 1 else f"{rid}_{k}")):
            k += 1
        rid = rid if k == 1 else f"{rid}_{k}"
        d = os.path.join(self.root, rid)
        os.makedirs(d)
        w = wave.open(os.path.join(d, "audio.wav"), "wb")
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(self.sr)
        self.cur = {"id": rid, "dir": d, "wav": w, "t0": t_audio, "name": name.strip()[:60],
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"), "snaps": [], "notes": [],
                    "last_tab": None, "samples": 0}
        return rid

    def write(self, block: np.ndarray):
        if self.cur is None:
            return
        self.cur["wav"].writeframes((np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes())
        self.cur["samples"] += len(block)

    def snapshot(self, t_audio: float, state: dict):
        """記一筆畫面狀態；TAB 沒變就不重複存（省空間）"""
        if self.cur is None:
            return
        s = {k: state[k] for k in SNAP_KEYS if k in state and state[k] is not None}
        tab = state.get("tab")
        if tab is not None and tab != self.cur["last_tab"]:
            s["tab"] = tab
            self.cur["last_tab"] = tab
        self.cur["snaps"].append([round(t_audio - self.cur["t0"], 3), s])

    def note(self, t_audio: float, name: str, midi: int, string=None, fret=None):
        if self.cur is None:
            return
        self.cur["notes"].append({"t": round(t_audio - self.cur["t0"], 3), "name": name, "midi": midi,
                                  "s": string, "f": fret})

    def stop(self, score: dict | None = None, score_t0: float | None = None) -> dict:
        """停止並儲存。score＝網頁用的樂譜資料（abc、play、bpm…）；score_t0＝樂譜第 0 格的音訊時間"""
        c = self.cur
        self.cur = None
        c["wav"].close()
        duration = c["samples"] / self.sr
        sc = None
        if score and score.get("abc") and score.get("play"):
            sc = {k: score[k] for k in ("abc", "play", "bpm", "sub", "beats") if k in score}
            # 樂譜第 0 格相對於錄音開頭的時間（回放時讓合成的譜和原始錄音對齊）
            sc["offset"] = round((score_t0 - c["t0"]) if score_t0 is not None else 0.0, 3)
            with open(os.path.join(c["dir"], "score.abc"), "w", encoding="utf-8") as fh:
                fh.write(sc["abc"] + "\n")
        meta = {"id": c["id"], "name": c["name"] or c["created"], "created": c["created"],
                "duration": round(duration, 2), "notes": len(c["notes"]), "has_score": sc is not None,
                "bpm": sc.get("bpm") if sc else None, "sub": sc.get("sub") if sc else None}
        session = dict(meta, sr=self.sr, snapshots=c["snaps"], note_events=c["notes"], score=sc)
        with open(os.path.join(c["dir"], "session.json"), "w", encoding="utf-8") as fh:
            json.dump(session, fh, ensure_ascii=False, separators=(",", ":"))
        with open(os.path.join(c["dir"], "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False)
        return meta

    def elapsed(self, t_audio: float) -> float:
        return 0.0 if self.cur is None else max(0.0, t_audio - self.cur["t0"])

    # ---------- 清單與檔案 ----------
    def list(self) -> list[dict]:
        out = []
        if not os.path.isdir(self.root):
            return out
        for rid in sorted(os.listdir(self.root), reverse=True):
            p = os.path.join(self.root, rid, "meta.json")
            if ID_RE.match(rid) and os.path.isfile(p):
                try:
                    with open(p, encoding="utf-8") as fh:
                        out.append(json.load(fh))
                except (OSError, ValueError):
                    pass
        return out

    def path(self, rid: str, fname: str) -> str | None:
        """只允許 recordings/<合法 id>/<固定幾種檔名>，避免讀到別的檔案"""
        if not ID_RE.match(rid or "") or fname not in ("audio.wav", "session.json", "score.abc", "score.svg"):
            return None
        p = os.path.join(self.root, rid, fname)
        return p if os.path.isfile(p) else None

    def delete(self, rid: str) -> bool:
        """刪除一筆錄音（整個資料夾）；只允許 recordings/ 底下合法的 id，正在錄的那筆不能刪"""
        if not ID_RE.match(rid or ""):
            return False
        if self.cur is not None and self.cur["id"] == rid:
            return False
        d = os.path.join(self.root, rid)
        if not os.path.isdir(d) or os.path.dirname(os.path.abspath(d)) != os.path.abspath(self.root):
            return False
        shutil.rmtree(d)
        return True

    def save_svg(self, rid: str, svg: str) -> bool:
        if not ID_RE.match(rid or "") or not os.path.isdir(os.path.join(self.root, rid)):
            return False
        if not svg.lstrip().startswith("<svg") or len(svg) > 5_000_000:
            return False
        with open(os.path.join(self.root, rid, "score.svg"), "w", encoding="utf-8") as fh:
            if "xmlns=" not in svg[:300]:
                svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
            fh.write(svg)
        return True


def selftest():
    import tempfile
    sr = 44100
    root = tempfile.mkdtemp()
    r = Recorder(root, sr)
    rid = r.start(10.0, "測試錄音")
    for k in range(20):                                    # 20 個區塊（約 0.93 秒）
        r.write(np.sin(np.arange(2048) * 0.05).astype(np.float32) * 0.3)
        r.snapshot(10.0 + k * 0.0464, {"state": "live", "name": "C4", "pos": [2, 1], "tab": [{"name": "C4"}],
                                       "score": {"abc": "不該存進快照"}})
    r.note(10.2, "C4", 60, 2, 1)
    meta = r.stop({"abc": "X:1\nK:C\nC4", "play": [[0, 4, 60, 0, 2, 1]], "bpm": 90, "sub": 8, "beats": 4}, 9.5)
    with open(os.path.join(root, rid, "session.json"), encoding="utf-8") as fh:
        ses = json.load(fh)
    with wave.open(os.path.join(root, rid, "audio.wav")) as w:
        secs = w.getnframes() / w.getframerate()
    checks = [
        ("WAV 長度正確", abs(secs - 20 * 2048 / sr) < 1e-6),
        ("畫面快照 20 筆，而且 TAB 沒變只存一次", len(ses["snapshots"]) == 20
         and sum("tab" in s for _, s in ses["snapshots"]) == 1),
        ("快照不含樂譜等大欄位", all("score" not in s for _, s in ses["snapshots"])),
        ("樂譜和原始錄音的對齊時間（−0.5 秒）", ses["score"]["offset"] == -0.5),
        ("清單讀得到", [m["id"] for m in r.list()] == [rid] and r.list()[0]["name"] == "測試錄音"),
        ("擋掉不合法的路徑", r.path("../../etc", "audio.wav") is None and r.path(rid, "x.py") is None),
        ("score.abc 有寫出", r.path(rid, "score.abc") is not None),
    ]
    rid2 = r.start(20.0, "正在錄")
    checks += [
        ("正在錄的那筆不能刪", not r.delete(rid2)),
        ("不合法的 id 不能刪", not r.delete("..") and not r.delete("../" + rid)),
        ("刪除後清單裡就沒有了", r.delete(rid) and rid not in [m["id"] for m in r.list()]
         and not os.path.exists(os.path.join(root, rid))),
    ]
    r.stop()
    for t, ok in checks:
        print(f"{'✓' if ok else '✗'} {t}")
    ok_all = all(ok for _, ok in checks)
    print("全部通過" if ok_all else "有測試沒過")
    return ok_all


if __name__ == "__main__":
    selftest()
