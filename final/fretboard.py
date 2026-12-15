#!/usr/bin/env python3
"""
吉他指板即時顯示：彈一個音，網頁上的指板就標出你按在哪一格
- 聽音：沿用 tuner.py 的 YIN 音高偵測（任意音模式）
- 顯示：內建小型網頁伺服器（只用 Python 標準函式庫），用 Server-Sent Events 即時推給瀏覽器
- 用法：
    python3 fretboard.py                  用預設麥克風，自動打開瀏覽器
    python3 fretboard.py --device 1       指定麥克風
    python3 fretboard.py --demo           不用麥克風，播放內建示範旋律
    python3 fretboard.py --wav song.wav   播放 WAV 檔
    python3 fretboard.py --host 0.0.0.0   讓同一個 Wi-Fi 的手機也能連（UNO Q 上用）
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import tuner as T
from detector import NoteDetector
from knockfilter import knock
from position import HandTracker, candidates

# ---------- 共用狀態（聽音執行緒寫入、網頁執行緒讀取） ----------
LOCK = threading.Lock()
STATE: dict = {"state": None, "rms": 0.0}
SEQ = [0]
CMDS: "queue.Queue[dict]" = queue.Queue()   # 網頁送來的滑鼠指令，交給聽音執行緒處理（避免兩個執行緒同時改 tracker）


NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SOLFEGE = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
TAB_LEN = 48                 # 網頁上顯示最近幾個音的 TAB（每列 16 個，最多 3 列）
CONFIRM_FRAMES = 2           # 同一個新音連續出現幾幀才算「彈了一個新音」
GAP_SEC = 1.0                # 兩個音相隔超過這個秒數（或中間有靜音）→ 視為停頓，換把位比較便宜
RESET_SEC = 2.0              # 靜音超過這個秒數 → 當作新的一段樂句，把位推論重新開始
OUTLIER_SEMITONES = 12       # 抗干擾：比最近的音高出超過幾個半音算離群（0 = 關閉）
OUTLIER_SEC = 0.28           # 抗干擾：離群的高音要持續多久才接受（撐不到就忽略）
ANCHOR_SEC = 60.0            # 滑鼠鎖定食指位置的時效：這麼久沒在那個把位彈任何音才自動解除
LEVEL_DROP_DB = 20.0         # 新音不能比最近彈的音小這麼多 dB（過濾小聲的背景聲音；0 = 關閉）
KNOCK_FILTER = True          # 敲擊過濾：泛音太少或衰減太快（像敲到琴體）的聲音不算數
DEBUG = False                # 在終端機印出每次判斷的理由


def midi_name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}", SOLFEGE[m % 12]


def publish(rms, state=None, f=None, cents=None, note=None, tracker=None, history=(),
            start_hand=None, gate=None, knocks=0, anchor=None):
    with LOCK:
        STATE.clear()
        STATE["state"] = state
        STATE["rms"] = round(float(rms), 5)
        STATE["start_hand"] = start_hand
        STATE["knocks"] = knocks
        if anchor and anchor[0]:
            STATE["anchor"], STATE["anchor_left"] = anchor[0], int(anchor[1])
        if gate is not None and gate.ignored:
            STATE["ignored"] = len(gate.ignored)
            STATE["ignored_last"] = midi_name(gate.ignored[-1])[0]
        if not state:                    # 靜音時也送出完整紀錄（之前的樂句＋這段樂句）
            pl = list(history) + (tracker.placements if tracker is not None else [])
            STATE["tab"] = [{"name": midi_name(x.midi)[0], "s": x.string, "f": x.fret, "hand": x.hand}
                            for x in pl[-TAB_LEN:]]
        if state and note is not None:
            name, sol = midi_name(note)
            pl = tracker.placements
            cur = pl[-1]
            STATE.update(
                f=round(f, 2), cents=round(cents, 1), name=name, sol=sol, midi=note,
                pos=[cur.string, cur.fret], hand=cur.hand,
                cands=[list(c) for c in candidates(note)],
                tab=[{"name": midi_name(x.midi)[0], "s": x.string, "f": x.fret, "hand": x.hand}
                     for x in (list(history) + pl)[-TAB_LEN:]])
        SEQ[0] += 1


# ---------- 音訊 → 音符事件 → 把位推論 ----------
def feed(blocks):
    """聽音執行緒：出錯時印出錯誤並重新開始，不會讓整個程式停擺"""
    import traceback
    while True:
        try:
            _feed(blocks)
            return
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            print("\n[聽音發生錯誤，已自動重新開始]")
            traceback.print_exc()
            time.sleep(0.5)


def _feed(blocks):
    """音訊 → NoteDetector（音高、撥弦、敲擊過濾、新音判斷）→ HandTracker（把位推論）→ 網頁"""
    det = NoteDetector(knock_filter=KNOCK_FILTER, level_drop_db=LEVEL_DROP_DB,
                       confirm_frames=CONFIRM_FRAMES, outlier_semitones=OUTLIER_SEMITONES,
                       outlier_frames=max(CONFIRM_FRAMES, round(OUTLIER_SEC * T.SR / T.HOP)))
    gate = det.gate
    tracker = HandTracker(window=16)
    knocks, since_rej = 0, 999   # 擋掉的敲擊／雜音次數（0.3 秒內連續擋掉的只算一次）
    rej_frames = int(0.3 * T.SR / T.HOP)
    cur = None                   # 目前確認的音（MIDI）
    gap = True                   # 下一個音之前是否有停頓
    frames_since_note = 0
    gap_frames = int(GAP_SEC * T.SR / T.HOP)
    last_f, last_c = None, 0.0
    history = []                 # 之前樂句的結果（只顯示在 TAB 上，不再參與推論）
    since_live = 0               # 距離上一次「真的琴弦聲」的幀數（被擋掉的聲音不算）
    reset_frames = int(RESET_SEC * T.SR / T.HOP)
    frame_no, anchor_last = 0, 0 # 食指鎖定：最後一次「在鎖定的把位彈音」或點擊的幀
    anchor_frames = int(ANCHOR_SEC * T.SR / T.HOP)

    def anchor_info():
        if tracker.anchor is None:
            return None
        return tracker.anchor, max(0, anchor_frames - (frame_no - anchor_last)) * T.HOP / T.SR

    def end_phrase():
        """一段樂句結束：結果留在 TAB 上，把位推論重新開始"""
        nonlocal history
        history = (history + tracker.placements)[-TAB_LEN:]
        tracker.reset()
        gate.new_phrase()

    def handle_clicks():
        """處理網頁的滑鼠指令：彈奏中→固定目前這個音；沒在彈→鎖定食指位置；也可以解除鎖定、清除紀錄"""
        nonlocal history, anchor_last
        while not CMDS.empty():
            cmd = CMDS.get_nowait()
            if cmd.get("clear"):
                tracker.set_anchor(None)
                cmd["reply"] = "已解除食指鎖定"
                cmd["event"].set()
                continue
            if cmd.get("clear_history"):
                history = []
                tracker.reset()
                gate.new_phrase()
                cmd["reply"] = "已清除紀錄"
                cmd["event"].set()
                continue
            st, fr = cmd["s"], cmd["f"]
            lock = f"，食指鎖定在第 {max(1, fr)} 格（{int(ANCHOR_SEC)} 秒沒在這裡彈才解除）"
            if cur is not None and tracker.notes:
                name = midi_name(tracker.notes[-1])[0]
                if tracker.pin_last(st, fr):
                    where = f"{st} 弦{'空弦' if fr == 0 else f'第 {fr} 格'}"
                    if fr > 0:
                        tracker.set_anchor(fr)
                        anchor_last = frame_no
                        cmd["reply"] = f"已把 {name} 固定在 {where}{lock}"
                    else:
                        cmd["reply"] = f"已把 {name} 固定在 {where}（空弦不鎖定手的位置）"
                else:
                    cmd["reply"] = f"{name} 沒辦法在 {st} 弦第 {fr} 格彈（請點空心圓）"
            else:
                if tracker.notes:
                    history = (history + tracker.placements)[-TAB_LEN:]
                tracker.set_start(fr if fr > 0 else 1)
                tracker.set_anchor(fr if fr > 0 else 1)
                anchor_last = frame_no
                gate.new_phrase()
                cmd["reply"] = f"下一段從這裡開始{lock}"
            cmd["event"].set()

    def idle_publish(rms):
        publish(rms, start_hand=None if tracker.notes else tracker.start_hand, gate=gate,
                knocks=knocks, anchor=anchor_info(), history=history, tracker=tracker)

    for block in blocks:
        frame_no += 1
        t_now = frame_no * T.HOP / T.SR
        handle_clicks()
        if tracker.anchor is not None and frame_no - anchor_last > anchor_frames:
            tracker.set_anchor(None)                 # 太久沒在鎖定的把位彈 → 自動解除
            if DEBUG:
                print(f"{t_now:7.2f}s [解除] 食指鎖定（{int(ANCHOR_SEC)} 秒沒在那個把位彈）")
        fr = det.push(block)
        frames_since_note += 1
        since_live += 1
        since_rej += 1
        if fr.rejected:                              # 被擋掉的聲音（敲擊、背景聲）
            if since_rej > rej_frames:
                knocks += 1
            if DEBUG:
                print(f"{t_now:7.2f}s [擋掉] {midi_name(fr.m)[0]:<4} {fr.f:7.1f} Hz：{fr.rejected}")
            since_rej = 0
        if fr.state is None:                         # 靜音
            cur, gap = None, True
            if since_live > reset_frames and tracker.notes:   # 停太久 → 新的一段樂句
                end_phrase()
            idle_publish(fr.rms)
            continue
        if fr.live:
            since_live = 0
        elif since_live > reset_frames and tracker.notes:
            # 2 秒以上沒有真的琴弦聲（中間只有被擋掉的聲音、或殘響）→ 這段樂句結束
            end_phrase()
            gate.step(None, False)
            cur, gap = None, True
            idle_publish(fr.rms)
            continue
        if fr.new is not None:
            if DEBUG:
                print(f"{t_now:7.2f}s [新音] {midi_name(fr.new)[0]:<4} {fr.f:7.1f} Hz  "
                      f"（{gate.last_reason}；通量 {det.onset.last_flux:.2f}、音量 {20 * np.log10(max(fr.rms, 1e-9)):.0f} dB）")
            tracker.add(fr.new, gap or frames_since_note > gap_frames)
            if tracker.anchor is not None and tracker.placements[-1].hand == tracker.anchor:
                anchor_last = frame_no               # 在鎖定的把位彈了音 → 時效重新計算
            gap, frames_since_note = False, 0
        cur = gate.cur
        if cur is None or not tracker.notes:         # 還沒確認任何音
            idle_publish(fr.rms)
            continue
        if fr.m == cur:                              # 只有跟目前的音一致時才更新頻率與偏差
            last_f, last_c = fr.f, (fr.mf - cur) * 100
        if last_f is None:
            last_f = fr.f
        publish(fr.rms, fr.state, last_f, last_c, cur, tracker, history, gate=gate, knocks=knocks,
                anchor=anchor_info())


def mic_blocks(device):
    import sounddevice as sd
    with sd.InputStream(samplerate=T.SR, channels=1, blocksize=T.HOP,
                        device=device, dtype="float32") as stream:
        while True:
            block, _ = stream.read(T.HOP)
            yield block[:, 0]


def recording(blocks, path):
    """一邊把聲音交給偵測，一邊錄成 16-bit WAV（每 46 ms 寫一次，程式中斷也保得住已錄的部分）"""
    import wave
    w = wave.open(path, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(T.SR)
    print(f"錄音中：{path}")
    try:
        for block in blocks:
            w.writeframes((np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes())
            yield block
    finally:
        w.close()


def realtime(signal: np.ndarray, loop: bool):
    """把一段音訊照真實時間速度切塊送出（示範與 WAV 用）"""
    dt = T.HOP / T.SR
    while True:
        t0 = time.perf_counter()
        for k, i in enumerate(range(0, len(signal) - T.HOP, T.HOP)):
            yield signal[i:i + T.HOP]
            wait = t0 + (k + 1) * dt - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        if not loop:
            return


def demo_signal():
    """示範：開放把位 C 大調音階 → 停頓 → 12 格把位樂句（E5 G4 D5 C5 D5 E5 F5 E5）
    第一段裡混入 2 個短暫的高音干擾（測試抗干擾）；停頓中和第二段各敲一下琴體（測試敲擊過濾）"""
    phrases = [[48, 50, 52, 53, 55, 57, 59, 60],          # C3 ~ C4，開放把位
               [76, 67, 74, 72, 74, 76, 77, 76]]          # 12 格把位（食指橫按 12 格）
    parts = []
    for ph in phrases:
        for m in ph:
            parts.append(T.pluck(440 * 2 ** ((m - 69) / 12), dur=0.7, seed=m) * 0.3)
        parts.append(np.zeros(int(T.SR * 3.0), dtype=np.float32))   # 停頓（會清除畫面、換把位）
    sig = np.concatenate(parts).astype(np.float32)
    for t0, fb in ((5.6 + 1.0, 112.0), (8.6 + 2.1 + 0.3, 108.0)):   # 停頓中敲一下、邊彈邊敲一下
        k = knock(T.SR, fb, seed=int(fb), amp=0.35)
        i = int(t0 * T.SR)
        sig[i:i + len(k)] += k[:len(sig) - i]
    for t0, m, dur in ((0.7 + 0.25, 74, 0.13), (2.8 + 0.2, 79, 0.15)):   # D3 上的 D5、G3 上的 G5
        t = np.arange(int(T.SR * dur)) / T.SR
        b = 0.25 * np.sin(np.pi * t / dur) ** 2 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t)
        i = int(t0 * T.SR)
        sig[i:i + len(b)] += b.astype(np.float32)
    return sig


# ---------- 網頁 ----------
PAGE = r"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>吉他指板即時顯示</title>
<style>
:root{--bg:#f6f3ee;--card:#fff;--ink:#2b2622;--mute:#8a8178;--line:#e4ddd3;
  --wood:#6b4a2f;--fret:#c9c2b8;--str:#e9dcc3;--hit:#e2572b;--alt:#e2572b;--ok:#2f9e6e;--warn:#d08a1e}
@media (prefers-color-scheme:dark){:root{--bg:#1c1a18;--card:#262320;--ink:#f1ece6;--mute:#9c948b;--line:#3a3531;
  --wood:#4a3322;--fret:#a8a198;--str:#d9caa9}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,"Noto Sans TC","Microsoft JhengHei",sans-serif}
main{max-width:1200px;margin:0 auto;padding:20px}
.top{display:grid;grid-template-columns:auto 1fr;gap:24px;align-items:center;background:var(--card);
  border:1px solid var(--line);border-radius:16px;padding:18px 24px}
.note{font-size:72px;font-weight:600;line-height:1;min-width:3.2ch;text-align:center}
.sol{font-size:20px;color:var(--mute);text-align:center;margin-top:6px}
.info{display:flex;flex-direction:column;gap:10px}
.row{display:flex;gap:18px;align-items:baseline;flex-wrap:wrap;font-size:18px}
.pos{font-size:26px;font-weight:600}
.alt{color:var(--mute);font-size:16px}
.meter{position:relative;height:34px;border-radius:8px;background:linear-gradient(90deg,transparent 0,transparent 100%);
  border:1px solid var(--line);overflow:hidden}
.meter .zone{position:absolute;left:45%;width:10%;top:0;bottom:0;background:var(--ok);opacity:.18}
.meter .mid{position:absolute;left:50%;top:0;bottom:0;width:2px;margin-left:-1px;background:var(--mute)}
.meter .needle{position:absolute;top:4px;bottom:4px;width:6px;margin-left:-3px;border-radius:3px;background:var(--hit);
  left:50%;transition:left .08s linear,opacity .2s}
.scale{display:flex;justify-content:space-between;color:var(--mute);font-size:12px;margin-top:2px}
.board{margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 10px}
svg{width:100%;height:auto;display:block}
.vol{height:6px;border-radius:3px;background:var(--line);overflow:hidden;width:160px;display:inline-block;vertical-align:middle}
.vol>div{height:100%;background:var(--ok);width:0;transition:width .08s}
.hold .note,.hold .pos{opacity:.45}
.idle .note,.idle .pos{opacity:.25}
.status{font-size:14px;color:var(--mute)}
.tabcard{margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:12px 10px}
.tabtitle{font-size:14px;color:var(--mute);margin:0 0 4px 10px}
#fb{cursor:pointer}
.hint{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--mute);margin:6px 10px 0}
#toast{color:var(--ok);font-weight:600;transition:opacity .3s}
#unlock,.btn{font:inherit;font-size:13px;padding:3px 10px;border-radius:8px;border:1px solid var(--ok);
  background:transparent;color:var(--ok);cursor:pointer}
#ign,#knk{transition:color .3s}#ign.flash,#knk.flash{color:var(--hit);font-weight:600}
</style></head>
<body><main id="app" class="idle">
<section class="top">
  <div><div class="note" id="note">—</div><div class="sol" id="sol">&nbsp;</div></div>
  <div class="info">
    <div class="row"><span class="pos" id="pos">等待彈奏</span><span class="alt" id="alt"></span></div>
    <div><div class="meter"><div class="zone"></div><div class="mid"></div><div class="needle" id="needle"></div></div>
      <div class="scale"><span>−50</span><span>−25</span><span>0 cents</span><span>+25</span><span>+50</span></div></div>
    <div class="row status"><span id="hz">— Hz</span><span id="cents"></span>
      <span>音量 <span class="vol"><div id="vol"></div></span></span><span id="conn">連線中…</span>
      <span id="ign"></span><span id="knk"></span></div>
  </div>
</section>
<section class="board"><svg id="fb" viewBox="0 0 1200 250" role="img" aria-label="吉他指板"></svg>
<div class="hint"><span>滑鼠：彈奏中點空心圓 → 固定目前的音，並把食指鎖定在那一格；沒在彈時點任一格 → 鎖定食指位置。
在鎖定的把位彈音就一直有效，太久沒在那裡彈才自動解除。</span>
<span><button id="unlock" style="display:none">解除鎖定</button> <span id="toast"></span></span></div></section>
<section class="tabcard"><div class="tabtitle" style="display:flex;justify-content:space-between;align-items:center">
<span>最近彈的音（TAB 譜，最多 48 個）<span id="tabcount"></span>：後面的音出現後，前面的位置可能被修正</span>
<button id="clearTab" class="btn">清除紀錄</button></div>
<svg id="tab" viewBox="0 0 1200 180" role="img" aria-label="TAB 譜"></svg></section>
</main>
<script>
const OPEN=[64,59,55,50,45,40];            // 1 弦（高音 E）到 6 弦（低音 E）
const OPEN_NAME=["E","B","G","D","A","E"];
const FRETS=24, NUT=100, L=1450, TOP=30, GAP=34;
const fx=n=>NUT+L*(1-Math.pow(2,-n/12));                  // 真實比例的琴格位置
const cx=n=>n===0?NUT-26:(fx(n-1)+fx(n))/2;                // 第 n 格的手指位置
const sy=s=>TOP+(s-1)*GAP;                                 // 第 s 弦的 y
const NS="http://www.w3.org/2000/svg";
const svg=document.getElementById("fb");
function el(tag,attrs,parent=svg){const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);parent.appendChild(e);return e}

// ---- 畫靜態指板 ----
const css=getComputedStyle(document.documentElement);
const C=k=>css.getPropertyValue(k).trim();
el("rect",{x:NUT,y:TOP-14,width:fx(FRETS)-NUT,height:GAP*5+28,rx:4,fill:C("--wood")});
[3,5,7,9,15,17,19,21].forEach(n=>el("circle",{cx:cx(n),cy:TOP+GAP*2.5,r:7,fill:C("--str"),opacity:.55}));
[12,24].forEach(n=>{el("circle",{cx:cx(n),cy:TOP+GAP*1.5,r:7,fill:C("--str"),opacity:.55});
                    el("circle",{cx:cx(n),cy:TOP+GAP*3.5,r:7,fill:C("--str"),opacity:.55})});
for(let n=1;n<=FRETS;n++)el("line",{x1:fx(n),x2:fx(n),y1:TOP-14,y2:TOP+GAP*5+14,stroke:C("--fret"),"stroke-width":2});
el("rect",{x:NUT-5,y:TOP-14,width:8,height:GAP*5+28,fill:C("--str")});      // 上弦枕
for(let s=1;s<=6;s++){
  el("line",{x1:NUT-48,x2:fx(FRETS),y1:sy(s),y2:sy(s),stroke:C("--str"),"stroke-width":0.8+s*0.45});
  const t=el("text",{x:8,y:sy(s)+5,fill:C("--mute"),"font-size":14});t.textContent=s+" "+OPEN_NAME[s-1];
}
for(let n=0;n<=FRETS;n++){const t=el("text",{x:cx(n),y:TOP+GAP*5+36,fill:C("--mute"),"font-size":13,"text-anchor":"middle"});t.textContent=n}
const handG=el("g",{});                 // 左手位置框（畫在圓點下面）
const dots=el("g",{});
const $=id=>document.getElementById(id);
const label=p=>`${p[0]} 弦 ${p[1]===0?"空弦":"第 "+p[1]+" 格"}`;

function drawHand(p,dim,text){
  handG.innerHTML="";
  if(!p)return;
  const x0=p<=1?NUT:fx(p-1), x1=fx(Math.min(FRETS,p+3));
  el("rect",{x:x0+2,y:TOP-12,width:x1-x0-4,height:GAP*5+24,rx:8,fill:C("--ok"),opacity:dim?0.10:0.2,
    stroke:C("--ok"),"stroke-width":2,"stroke-dasharray":"6 4"},handG);
  const t=el("text",{x:(x0+x1)/2,y:TOP-18,fill:C("--ok"),"font-size":13,"font-weight":600,"text-anchor":"middle"},handG);
  t.textContent=text||`左手：食指第 ${p} 格`;
}

// ---- 滑鼠：點指板 → 送到 Python ----
const hoverG=el("g",{"pointer-events":"none"});
function cellAt(e){
  const pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;
  const q=pt.matrixTransform(svg.getScreenCTM().inverse());
  if(q.y<TOP-20||q.y>TOP+GAP*5+20||q.x<NUT-50||q.x>fx(FRETS))return null;
  const s=Math.max(1,Math.min(6,Math.round((q.y-TOP)/GAP)+1));
  let f=0;
  if(q.x>=NUT){for(let n=1;n<=FRETS;n++){if(q.x<fx(n)){f=n;break}}}
  return {s,f};
}
svg.addEventListener("mousemove",e=>{
  hoverG.innerHTML="";const c=cellAt(e);if(!c)return;
  el("circle",{cx:cx(c.f),cy:sy(c.s),r:13,fill:"none",stroke:C("--ok"),"stroke-width":2,"stroke-dasharray":"3 3"},hoverG);
});
svg.addEventListener("mouseleave",()=>hoverG.innerHTML="");
let toastTimer=null;
function toast(msg){const t=$("toast");t.textContent=msg;t.style.opacity=1;clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>t.style.opacity=0,4000)}
async function post(body){
  try{const r=await fetch("/pin",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    toast((await r.json()).msg)}catch(err){toast("送出失敗："+err)}
}
svg.addEventListener("click",e=>{const c=cellAt(e);if(c)post(c)});
$("unlock").addEventListener("click",()=>post({clear:true}));
$("clearTab").addEventListener("click",()=>{post({clear_history:true});drawTab([])});
function drawDots(cands,pos,dim){
  dots.innerHTML="";
  cands.forEach(c=>{
    const main=pos&&c[0]===pos[0]&&c[1]===pos[1];
    el("circle",{cx:cx(c[1]),cy:sy(c[0]),r:main?15:11,fill:main?C("--hit"):"none",stroke:C("--alt"),
      "stroke-width":main?0:2.5,opacity:(dim?0.45:1)*(main?1:0.7)},dots);
    if(main){const t=el("text",{x:cx(c[1]),y:sy(c[0])+5,fill:"#fff","font-size":13,"font-weight":700,
      "text-anchor":"middle",opacity:dim?0.6:1},dots);t.textContent=c[1]}
  });
}

// ---- TAB 譜：最多 48 個音，每列 16 個 ----
const tab=$("tab"), TX=62, PER=16, TW=(1200-TX-16)/PER, TG=20, RH=TG*5+78;
function drawTab(items){
  items=items||[];
  const rows=Math.max(1,Math.ceil(items.length/PER));
  tab.setAttribute("viewBox",`0 0 1200 ${rows*RH}`);
  tab.innerHTML="";
  for(let r=0;r<rows;r++){
    const top=r*RH+40;
    for(let s=1;s<=6;s++){
      el("line",{x1:TX-8,x2:TX+TW*PER,y1:top+(s-1)*TG,y2:top+(s-1)*TG,stroke:C("--line"),"stroke-width":1.2},tab);
      const t=el("text",{x:14,y:top+(s-1)*TG+5,fill:C("--mute"),"font-size":12},tab);t.textContent=s+" "+OPEN_NAME[s-1];
    }
  }
  items.forEach((it,i)=>{
    const r=Math.floor(i/PER), c=i%PER, top=r*RH+40;
    const x=TX+TW*c+TW/2, y=top+(it.s-1)*TG, last=i===items.length-1;
    const n=el("text",{x,y:top-16,fill:last?C("--hit"):C("--mute"),"font-size":12,"text-anchor":"middle",
      "font-weight":last?700:400},tab);n.textContent=it.name;
    el("rect",{x:x-14,y:y-10,width:28,height:20,rx:5,fill:last?C("--hit"):C("--card"),stroke:last?"none":C("--line")},tab);
    const t=el("text",{x,y:y+5,fill:last?"#fff":C("--ink"),"font-size":13,"font-weight":600,"text-anchor":"middle"},tab);
    t.textContent=it.f;
    const h=el("text",{x,y:top+5*TG+24,fill:C("--ok"),"font-size":11,"text-anchor":"middle"},tab);h.textContent="食"+it.hand;
  });
  $("tabcount").textContent=items.length?`（${items.length} 個音）`:"";
}
drawTab([]);

// ---- 接收即時資料（切音符、把位推論都在 Python 端做） ----
let ignCount=0, knkCount=0;
function update(d){
  const app=$("app");
  $("unlock").style.display=d.anchor?"inline-block":"none";
  const lock=d.anchor?`食指鎖定第 ${d.anchor} 格（${d.anchor_left} 秒內沒在這裡彈就解除）`:"";
  if(d.knocks&&d.knocks!==knkCount){
    knkCount=d.knocks;const k=$("knk");
    k.textContent=`已擋掉敲擊／雜音 ${d.knocks} 次`;
    k.classList.add("flash");setTimeout(()=>k.classList.remove("flash"),1200);
  }
  if(d.ignored&&d.ignored!==ignCount){
    ignCount=d.ignored;const g=$("ign");
    g.textContent=`抗干擾：已忽略 ${d.ignored} 個離群高音（最近 ${d.ignored_last}）`;
    g.classList.add("flash");setTimeout(()=>g.classList.remove("flash"),1200);
  }
  $("vol").style.width=Math.max(0,Math.min(100,(20*Math.log10(Math.max(d.rms,1e-6))+60)/60*100))+"%";
  if(!d.state){app.className="idle";$("note").textContent="—";$("sol").innerHTML="&nbsp;";
    $("pos").textContent="等待彈奏";$("alt").textContent="";$("hz").textContent="— Hz";$("cents").textContent="";
    $("needle").style.opacity=0;dots.innerHTML="";
    drawTab(d.tab||[]);
    if(d.anchor)drawHand(d.anchor,true,lock);
    else if(d.start_hand)drawHand(d.start_hand,true,`起始把位：食指第 ${d.start_hand} 格`);else handG.innerHTML="";
    return}
  const dim=d.state==="hold";
  app.className=dim?"hold":"";
  $("note").textContent=d.name;$("sol").textContent=d.sol;
  $("hz").textContent=d.f.toFixed(2)+" Hz";
  $("cents").textContent=(d.cents>=0?"+":"")+d.cents.toFixed(1)+" cents";
  const nd=$("needle");nd.style.opacity=1;nd.style.left=(50+Math.max(-50,Math.min(50,d.cents)))+"%";
  nd.style.background=Math.abs(d.cents)<=5?C("--ok"):C("--hit");
  drawHand(d.hand,dim,d.anchor?(d.hand===d.anchor?lock:`左手：食指第 ${d.hand} 格（${lock}）`):null);
  drawDots(d.cands,d.pos,dim);
  $("pos").textContent=label(d.pos);
  const others=d.cands.filter(c=>!(c[0]===d.pos[0]&&c[1]===d.pos[1])).map(label);
  $("alt").textContent=others.length?"其他可能："+others.join("、"):"";
  drawTab(d.tab);
}
function connect(){
  const es=new EventSource("/events");
  es.onopen=()=>$("conn").textContent="● 已連線";
  es.onmessage=e=>update(JSON.parse(e.data));
  es.onerror=()=>{$("conn").textContent="○ 連線中斷，重新連線中…"};
}
connect();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):          # 不在終端機印每一個請求
        pass

    def do_POST(self):
        if self.path != "/pin":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}")
            if data.get("clear"):
                cmd = {"clear": True, "event": threading.Event(), "reply": None}
            elif data.get("clear_history"):
                cmd = {"clear_history": True, "event": threading.Event(), "reply": None}
            else:
                cmd = {"s": int(data["s"]), "f": int(data["f"]), "event": threading.Event(), "reply": None}
        except (ValueError, KeyError):
            self.send_error(400)
            return
        CMDS.put(cmd)
        cmd["event"].wait(1.0)              # 等聽音執行緒處理（每 46 ms 檢查一次）
        body = json.dumps({"msg": cmd["reply"] or "沒有回應，請再點一次"}, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last = -1
            try:
                while True:
                    with LOCK:
                        seq, data = SEQ[0], json.dumps(STATE, ensure_ascii=False)
                    if seq != last:
                        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        last = seq
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_error(404)


def main():
    global OUTLIER_SEMITONES, OUTLIER_SEC, KNOCK_FILTER, DEBUG, ANCHOR_SEC, LEVEL_DROP_DB
    ap = argparse.ArgumentParser(description="吉他指板即時顯示")
    ap.add_argument("--device", type=int, default=None, help="麥克風裝置編號")
    ap.add_argument("--demo", action="store_true", help="播放內建示範旋律，不用麥克風")
    ap.add_argument("--wav", help="播放 WAV 檔")
    ap.add_argument("--host", default="127.0.0.1", help="UNO Q 上用 0.0.0.0 讓手機連線")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gate", type=float, default=T.RMS_GATE, help="音量門檻")
    ap.add_argument("--outlier", type=int, default=OUTLIER_SEMITONES,
                    help=f"抗干擾：高出幾個半音算離群，0 = 關閉（預設 {OUTLIER_SEMITONES}）")
    ap.add_argument("--outlier-ms", type=int, default=int(OUTLIER_SEC * 1000),
                    help=f"抗干擾：離群高音要持續幾毫秒才接受（預設 {int(OUTLIER_SEC * 1000)}）")
    ap.add_argument("--anchor-sec", type=float, default=ANCHOR_SEC,
                    help=f"滑鼠鎖定食指位置的時效：幾秒沒在那個把位彈才自動解除（預設 {int(ANCHOR_SEC)}）")
    ap.add_argument("--no-knock-filter", action="store_true", help="關閉敲擊過濾")
    ap.add_argument("--level-db", type=float, default=LEVEL_DROP_DB,
                    help=f"新音不能比最近彈的音小幾 dB（過濾小聲的背景聲音，0 = 關閉；預設 {int(LEVEL_DROP_DB)}）")
    ap.add_argument("--record", metavar="FILE.wav", help="把收到的聲音錄成 WAV 檔（回報問題用）")
    ap.add_argument("--debug", action="store_true", help="在終端機印出每次擋掉／接受的理由")
    ap.add_argument("--no-browser", action="store_true", help="不要自動打開瀏覽器")
    a = ap.parse_args()
    T.RMS_GATE = a.gate
    OUTLIER_SEMITONES, OUTLIER_SEC = a.outlier, a.outlier_ms / 1000
    KNOCK_FILTER, DEBUG = not a.no_knock_filter, a.debug
    ANCHOR_SEC = a.anchor_sec
    LEVEL_DROP_DB = a.level_db

    if a.demo:
        source = realtime(demo_signal(), loop=True)
    elif a.wav:
        source = realtime(T.read_wav(a.wav), loop=True)
    else:
        source = mic_blocks(a.device)
    if a.record:
        source = recording(source, a.record)
    threading.Thread(target=feed, args=(source,), daemon=True).start()

    server = ThreadingHTTPServer((a.host, a.port), Handler)
    server.daemon_threads = True
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}/"
    print(f"指板顯示已啟動：{url}")
    if a.host == "0.0.0.0":
        print("同一個 Wi-Fi 的裝置可以用這台機器的 IP 連線，例如 http://<IP>:%d/" % a.port)
    print("按 Ctrl+C 結束")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n結束")


if __name__ == "__main__":
    main()
