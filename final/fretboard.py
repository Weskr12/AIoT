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
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import tuner as T

# ---------- 共用狀態（聽音執行緒寫入、網頁執行緒讀取） ----------
LOCK = threading.Lock()
STATE: dict = {"state": None, "rms": 0.0}
SEQ = [0]


def publish(f, state, rms):
    with LOCK:
        STATE.clear()
        STATE["state"] = state
        STATE["rms"] = round(float(rms), 5)
        if f is not None:
            name, sol, _, c = T.note_of(f)
            STATE.update(f=round(f, 2), name=name, sol=sol, cents=round(c, 1),
                         midi=int(round(69 + 12 * np.log2(f / 440.0))))
        SEQ[0] += 1


# ---------- 音訊來源 ----------
def feed(blocks):
    """把一連串 HOP 大小的音訊區塊送進 Tuner，並發布結果"""
    tuner = T.Tuner()
    buf = np.zeros(T.FRAME, dtype=np.float32)
    for block in blocks:
        buf = np.roll(buf, -T.HOP)
        buf[-T.HOP:] = block
        f, state = tuner.process(buf)
        publish(f, state, tuner.rms)


def mic_blocks(device):
    import sounddevice as sd
    with sd.InputStream(samplerate=T.SR, channels=1, blocksize=T.HOP,
                        device=device, dtype="float32") as stream:
        while True:
            block, _ = stream.read(T.HOP)
            yield block[:, 0]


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
    """示範：六條空弦，再彈一段跨弦的 C 大調音階"""
    midis = [40, 45, 50, 55, 59, 64,            # 空弦 E A D G B E
             48, 50, 52, 53, 55, 57, 59, 60,    # C3 大調音階
             60, 62, 64, 65, 67, 69, 71, 72]    # C4 大調音階
    parts = [T.pluck(440 * 2 ** ((m - 69) / 12), dur=0.9, seed=m) * 0.3 for m in midis]
    parts.append(np.zeros(int(T.SR * 2.5), dtype=np.float32))   # 停一下，看保留與清除
    return np.concatenate(parts).astype(np.float32)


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
</style></head>
<body><main id="app" class="idle">
<section class="top">
  <div><div class="note" id="note">—</div><div class="sol" id="sol">&nbsp;</div></div>
  <div class="info">
    <div class="row"><span class="pos" id="pos">等待彈奏</span><span class="alt" id="alt"></span></div>
    <div><div class="meter"><div class="zone"></div><div class="mid"></div><div class="needle" id="needle"></div></div>
      <div class="scale"><span>−50</span><span>−25</span><span>0 cents</span><span>+25</span><span>+50</span></div></div>
    <div class="row status"><span id="hz">— Hz</span><span id="cents"></span>
      <span>音量 <span class="vol"><div id="vol"></div></span></span><span id="conn">連線中…</span></div>
  </div>
</section>
<section class="board"><svg id="fb" viewBox="0 0 1200 250" role="img" aria-label="吉他指板"></svg></section>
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
const dots=el("g",{});

// ---- 依音高找位置：模擬左手「把位」 ----
// 左手一次大約涵蓋 4 格（anchor ~ anchor+3）。在範圍內的位置成本最低；
// 空弦不用按，隨時彈得到；超出範圍就要移動手，移越遠成本越高；同樣成本時偏好低把位。
let prev=null, anchor=1;
function candidates(midi){const c=[];OPEN.forEach((o,i)=>{const f=midi-o;if(f>=0&&f<=FRETS)c.push({s:i+1,f})});return c}
function cost(p){
  if(p.f===0)return anchor<=2?0.05:0.5;   // 低把位時很常用空弦
  if(p.f>=anchor&&p.f<=anchor+3)return 0.02*p.f;
  const out=p.f<anchor?anchor-p.f:p.f-(anchor+3);
  return 1+out+0.02*p.f;
}
function pick(c){
  if(!c.length)return null;
  const m=c.reduce((a,b)=>cost(b)<cost(a)?b:a);
  if(m.f>0){if(m.f<anchor)anchor=m.f;else if(m.f>anchor+3)anchor=m.f-3}
  return m;
}
const label=p=>`${p.s} 弦 ${p.f===0?"空弦":"第 "+p.f+" 格"}`;
function drawDots(c,main,dim){
  dots.innerHTML="";
  c.forEach(p=>{
    const isMain=main&&p.s===main.s&&p.f===main.f;
    el("circle",{cx:cx(p.f),cy:sy(p.s),r:isMain?15:11,fill:isMain?C("--hit"):"none",stroke:C("--alt"),
      "stroke-width":isMain?0:2.5,opacity:(dim?0.45:1)*(isMain?1:0.7)},dots);
    if(isMain){const t=el("text",{x:cx(p.f),y:sy(p.s)+5,fill:"#fff","font-size":13,"font-weight":700,
      "text-anchor":"middle",opacity:dim?0.6:1},dots);t.textContent=p.f}
  });
}

// ---- 接收即時資料 ----
const $=id=>document.getElementById(id);
let lastMidi=null, pendMidi=null, pendCount=0;
function update(d){
  const app=$("app");
  $("vol").style.width=Math.max(0,Math.min(100,(20*Math.log10(Math.max(d.rms,1e-6))+60)/60*100))+"%";
  if(!d.state){app.className="idle";$("note").textContent="—";$("sol").innerHTML="&nbsp;";
    $("pos").textContent="等待彈奏";$("alt").textContent="";$("hz").textContent="— Hz";$("cents").textContent="";
    $("needle").style.opacity=0;dots.innerHTML="";lastMidi=null;anchor=1;return}   // 停頓後手回到低把位
  // 防抖：同一個新音連續出現 2 次才換，避免撥弦瞬間的雜音把畫面和手「拉走」
  if(d.midi!==lastMidi){
    if(d.state!=="live")return;
    if(d.midi===pendMidi)pendCount++;else{pendMidi=d.midi;pendCount=1}
    if(pendCount<2&&lastMidi!==null)return;   // 還沒確定 → 整個畫面維持上一個音
    const m=pick(candidates(d.midi));if(m)prev=m;lastMidi=d.midi;pendMidi=null;
  }
  app.className=d.state==="hold"?"hold":"";
  $("note").textContent=d.name;$("sol").textContent=d.sol;
  $("hz").textContent=d.f.toFixed(2)+" Hz";
  $("cents").textContent=(d.cents>=0?"+":"")+d.cents.toFixed(1)+" cents";
  const nd=$("needle");nd.style.opacity=1;nd.style.left=(50+Math.max(-50,Math.min(50,d.cents)))+"%";
  nd.style.background=Math.abs(d.cents)<=5?C("--ok"):C("--hit");
  const c=candidates(d.midi);
  const main=c.find(p=>prev&&p.s===prev.s&&p.f===prev.f)||null;
  drawDots(c,main,d.state==="hold");
  $("pos").textContent=main?label(main):"超出指板範圍";
  const others=c.filter(p=>p!==main).map(label);
  $("alt").textContent=others.length?"其他可能："+others.join("、"):"";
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
    ap = argparse.ArgumentParser(description="吉他指板即時顯示")
    ap.add_argument("--device", type=int, default=None, help="麥克風裝置編號")
    ap.add_argument("--demo", action="store_true", help="播放內建示範旋律，不用麥克風")
    ap.add_argument("--wav", help="播放 WAV 檔")
    ap.add_argument("--host", default="127.0.0.1", help="UNO Q 上用 0.0.0.0 讓手機連線")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gate", type=float, default=T.RMS_GATE, help="音量門檻")
    ap.add_argument("--no-browser", action="store_true", help="不要自動打開瀏覽器")
    a = ap.parse_args()
    T.RMS_GATE = a.gate

    if a.demo:
        source = realtime(demo_signal(), loop=True)
    elif a.wav:
        source = realtime(T.read_wav(a.wav), loop=True)
    else:
        source = mic_blocks(a.device)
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
