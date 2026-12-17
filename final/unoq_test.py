"""在 UNO Q（或任何電腦）上跑完整測試，結果印在螢幕上並存成 unoq_test_report.txt。

    python3 unoq_test.py                    全部測試
    python3 unoq_test.py --mic-wav mic.wav  另外分析一段麥克風錄音（board/setup.sh 會先用 arecord 錄好）

測試項目：
  1. 各模組自我測試（音高、新音判斷、敲擊過濾、指法、節奏、延遲校正、錄製）
  2. 處理速度：每 46 ms 的聲音要花多久處理，要遠小於 46 ms 才跟得上即時
  3. 網頁伺服器：用示範旋律啟動，檢查網頁、五線譜程式庫、即時音符串流都正常
  4. 麥克風（有給錄音檔時）：音量和抓到的音高
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

LINES: list[str] = []
RESULTS: list[tuple[str, bool, str]] = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def result(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    say(f"  {'✓' if ok else '✗'} {name}  {detail}")


def selftests():
    say("【1】各模組自我測試")
    mods = [("tuner.py", ["--selftest"]), ("position.py", []), ("notegate.py", []), ("knockfilter.py", []),
            ("detector.py", []), ("rhythm.py", []), ("calib.py", []), ("recorder.py", [])]
    for f, args in mods:
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, f, *args], capture_output=True, text=True, timeout=900)
        dt = time.perf_counter() - t0
        out = (p.stdout + p.stderr).strip().splitlines()
        bad = p.returncode != 0 or any("✗" in l or "失敗" in l for l in out)
        result(f, not bad, f"{dt:.1f} 秒" + (f"｜{out[-1][:80]}" if bad and out else ""))


def bench():
    say("【2】處理速度（示範旋律 + 雜訊，不等真實時間，全速跑）")
    import fretboard as FB
    import tuner as T
    sig = FB.demo_signal()
    rng = np.random.default_rng(0)
    sig = (sig + 0.002 * rng.standard_normal(len(sig))).astype(np.float32)
    n = len(sig) // T.HOP
    stamps = []

    def gen():
        for j in range(n):
            stamps.append(time.perf_counter())
            yield sig[j * T.HOP:(j + 1) * T.HOP]
        stamps.append(time.perf_counter())

    t0 = time.perf_counter()
    FB.feed(gen())
    total = time.perf_counter() - t0
    per = np.diff(stamps)[1:] * 1000          # 第一塊含初始化，不算
    hop_ms = T.HOP / T.SR * 1000
    p50, p95, p99, mx = np.percentile(per, [50, 95, 99, 100])
    audio = n * T.HOP / T.SR
    say(f"    {audio:.1f} 秒的聲音花了 {total:.2f} 秒處理（即時倍數 {audio / total:.1f}×）")
    say(f"    每塊（{hop_ms:.1f} ms 的聲音）：中位數 {p50:.1f} ms、95% {p95:.1f} ms、99% {p99:.1f} ms、最慢 {mx:.1f} ms")
    result("即時處理", p99 < hop_ms * 0.6, f"99% 的區塊在 {p99:.1f} ms 內處理完（上限 {hop_ms:.1f} ms）")
    return audio / total


def server():
    say("【3】網頁伺服器（示範旋律）")
    port = 8765
    p = subprocess.Popen([sys.executable, "-u", "fretboard.py", "--demo", "--no-browser", "--host", "0.0.0.0",
                          "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen(base + "/", timeout=1).read()
                break
            except OSError:
                time.sleep(0.2)
        html = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
        result("網頁", "吉他指板" in html, f"{len(html) // 1024} KB")
        js = urllib.request.urlopen(base + "/abcjs.js", timeout=5).read()
        result("五線譜程式庫（離線）", len(js) > 100_000, f"{len(js) // 1024} KB")
        recs = json.loads(urllib.request.urlopen(base + "/recordings", timeout=5).read())
        result("錄音清單", isinstance(recs, list), f"{len(recs)} 筆")
        notes, events, t0 = set(), 0, time.time()
        with urllib.request.urlopen(base + "/events", timeout=10) as r:
            while time.time() - t0 < 6:
                line = r.readline().decode("utf-8").strip()
                if line.startswith("data:"):
                    events += 1
                    d = json.loads(line[5:])
                    if d.get("name"):
                        notes.add(d["name"])
        rate = events / (time.time() - t0)
        result("即時串流", events > 30 and len(notes) >= 3,
               f"6 秒收到 {events} 次更新（每秒 {rate:.0f} 次）、{len(notes)} 種音：{' '.join(sorted(notes))}")
    except Exception as e:
        result("網頁伺服器", False, repr(e))
    finally:
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()


def mic(path):
    say(f"【4】麥克風錄音：{path}")
    import tuner as T
    try:
        x = T.read_wav(path)
    except Exception as e:
        result("讀取錄音", False, repr(e))
        return
    dur = len(x) / T.SR
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    db = 20 * np.log10(max(rms, 1e-9))
    from fretboard import midi_name
    tn = T.Tuner()
    names = []
    for j in range(0, len(x) - T.FRAME, T.HOP):
        f, st = tn.process(x[j:j + T.FRAME])
        if st == "live" and f:
            names.append(midi_name(int(round(69 + 12 * np.log2(f / 440))))[0])
    result("收到聲音", dur > 1 and peak > 0.003, f"{dur:.1f} 秒，平均 {db:.0f} dBFS，峰值 {peak:.3f}")
    if names:
        top = max(set(names), key=names.count)
        say(f"    抓到的音：{top}（{names.count(top)} 次）；全部：{' '.join(sorted(set(names)))}")
    else:
        say("    沒有抓到穩定的音（測試時沒撥弦，或麥克風太小聲）")


def main():
    ap = argparse.ArgumentParser(description="UNO Q 測試")
    ap.add_argument("--mic-wav", help="麥克風錄音（setup.sh 用 arecord 錄的）")
    ap.add_argument("--skip-selftest", action="store_true")
    a = ap.parse_args()
    say("吉他指板系統測試")
    say(f"  機器：{platform.machine()}｜{platform.platform()}｜Python {platform.python_version()}｜numpy {np.__version__}"
        f"｜CPU {os.cpu_count()} 核")
    say()
    if not a.skip_selftest:
        selftests()
        say()
    bench()
    say()
    server()
    if a.mic_wav:
        say()
        mic(a.mic_wav)
    say()
    bad = [r for r in RESULTS if not r[1]]
    say(f"總結：{len(RESULTS) - len(bad)}/{len(RESULTS)} 項通過" + ("" if not bad else "｜沒通過：" + "、".join(r[0] for r in bad)))
    with open(os.path.join(HERE, "unoq_test_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
