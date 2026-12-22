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
    python3 fretboard.py --alsa           用 arecord 收音（UNO Q：不用裝 sounddevice）
    arecord … | python3 fretboard.py --stdin   從管線讀聲音（UNO Q 用 Docker 時）
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import tuner as T
from detector import NoteDetector
from rhythm import Quantizer
from calib import LatencyCalibrator
from recorder import Recorder
from knockfilter import knock
from position import HandTracker, candidates
from micsource import AUTO, WEB, MicSource, alsa_auto, alsa_list

# ---------- 共用狀態（聽音執行緒寫入、網頁執行緒讀取） ----------
LOCK = threading.Lock()
STATE: dict = {"state": None, "rms": 0.0}
SEQ = [0]
MIC: MicSource | None = None   # 網頁上可以換的麥克風（示範／WAV／stdin 模式時是 None）
HTTPS_PORT: int | None = None  # 有開 https 時的連接埠（瀏覽器要在安全連線下才能用麥克風）
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"   # WebSocket 規格（RFC 6455）固定的字串
REC = Recorder(os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings"), T.SR)   # 錄製（聲音＋畫面＋樂譜）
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
RELEASE_MODE = "easy"        # 斷音：easy 容易斷／normal 一般／hard 不容易斷
LEVEL_DROP_DB = 20.0         # 新音不能比最近彈的音小這麼多 dB（過濾小聲的背景聲音；0 = 關閉）
KNOCK_FILTER = True          # 敲擊過濾：泛音太少或衰減太快（像敲到琴體）的聲音不算數
DEBUG = False                # 在終端機印出每次判斷的理由


def midi_name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}", SOLFEGE[m % 12]


def publish(rms, state=None, f=None, cents=None, note=None, tracker=None, history=(),
            start_hand=None, gate=None, knocks=0, anchor=None, score=None, diag=None, calib=None, rec=None):
    with LOCK:
        STATE.clear()
        STATE["state"] = state
        STATE["rms"] = round(float(rms), 5)
        STATE["start_hand"] = start_hand
        STATE["knocks"] = knocks
        if score is not None:
            STATE["score"] = score
        if diag is not None:
            STATE["diag"] = diag
        if calib is not None:
            STATE["calib"] = calib
        if rec is not None:
            STATE["rec"] = rec
        if anchor and anchor[0]:
            STATE["anchor"], STATE["anchor_left"] = anchor[0], int(anchor[1])
        if gate is not None and gate.ignored:
            STATE["ignored"] = len(gate.ignored)
            STATE["ignored_last"] = midi_name(gate.ignored[-1])[0]
        if not state:                    # 靜音時也送出完整紀錄（之前的樂句＋這段樂句）
            pl = list(history) + (tracker.phrase() if tracker is not None else [])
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
                     for x in (list(history) + tracker.phrase())[-TAB_LEN:]])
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
    det = NoteDetector(knock_filter=KNOCK_FILTER, level_drop_db=LEVEL_DROP_DB, release=RELEASE_MODE,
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
    qz = Quantizer()             # 節拍器開著時，把音對齊格子寫成譜
    cal = LatencyCalibrator(T.SR)   # 延遲校正：節拍器打 8 下，量麥克風收到的時間差
    cal_id = 0                   # 每次量完 +1（網頁靠這個知道有新結果）
    rec_saved = {"meta": None, "ver": 0, "stop_at": None}   # 最近一次儲存的錄音（網頁靠 ver 知道要重新整理清單）
    calib_done = False           # 前幾個音彈完後自動校正一次延遲
    block_wall = time.monotonic()   # 上一個音訊區塊處理完的時間（換算網頁指令的時間點用）
    frame_no, anchor_last = 0, 0 # 食指鎖定：最後一次「在鎖定的把位彈音」或點擊的幀
    anchor_frames = int(ANCHOR_SEC * T.SR / T.HOP)

    def anchor_info():
        if tracker.anchor is None:
            return None
        return tracker.anchor, max(0, anchor_frames - (frame_no - anchor_last)) * T.HOP / T.SR

    def end_phrase():
        """一段樂句結束：結果留在 TAB 上，把位推論重新開始"""
        nonlocal history
        history = (history + tracker.phrase())[-TAB_LEN:]
        tracker.reset()
        gate.new_phrase()

    def score_info():
        if not qz.running and not qz.notes:
            return {"running": False, "abc": "", "bpm": qz.bpm, "sub": qz.sub}
        now = det.n * T.HOP / T.SR
        open_note = qz.notes and qz.notes[-1].end_q is None
        abc = qz.abc(qz.slot(now) if (open_note and qz.running) else None)
        offs = [abs(x.offset_ms) for x in qz.notes[-8:]]
        return {"running": qz.running, "abc": abc, "bpm": qz.bpm, "sub": qz.sub, "beats": qz.beats,
                "n": len(qz.notes), "off": round(sum(offs) / len(offs)) if offs else None,
                "play": qz.play}

    def handle_metro(cmd):
        """節拍器指令：開始（網頁送來的時間換算成音訊時間）、停止、校正、清除譜"""
        nonlocal calib_done
        act = cmd["metro"]
        if act == "start" and isinstance(cmd.get("params"), dict):   # 錄製時一起開：參數放在 params
            cmd = dict(cmd["params"], recv=cmd["recv"])
        if act in ("start", "start_rel"):
            bpm, sub, beats = float(cmd["bpm"]), int(cmd["sub"]), int(cmd.get("beats", 4))
            now_audio = det.n * T.HOP / T.SR
            if act == "start":
                # 網頁送出指令的那一刻，對應到音訊時間：上一個區塊的時間＋（收到指令－上一個區塊處理完）
                recv_audio = now_audio + (cmd["recv"] - block_wall)
                t0 = recv_audio + cmd.get("lead_ms", 200) / 1000 + cmd.get("latency_ms", 0) / 1000 \
                    + cmd.get("countin", 1) * beats * 60.0 / bpm
            else:
                t0 = now_audio + float(cmd["t0_rel"])          # 示範模式：知道確切時間
            qz.start(t0, bpm, sub, beats)
            calib_done = act == "start_rel"
            return f"節拍器開始：{int(bpm)} BPM、最小 {sub} 分音符、{beats}/4 拍"
        if act == "release_mode":
            mode = cmd.get("value", "easy")
            if mode in ("easy", "normal", "hard"):
                det.set_release(mode)
                return "斷音：" + {"easy": "容易斷", "normal": "一般", "hard": "不容易斷"}[mode]
            return "?"
        if act == "calib_start":
            # 和「開始節拍器」同一套時間換算，但不加任何延遲：量到的差就是要補的延遲
            now_audio = det.n * T.HOP / T.SR
            t0 = now_audio + (cmd["recv"] - block_wall) + cmd.get("lead_ms", 300) / 1000
            mode = "speaker" if cmd.get("mode", "speaker") == "speaker" else "pluck"
            cal.start(t0, 60.0 / float(cmd.get("bpm", 100)), int(cmd.get("beats", 8)), mode)
            return "測量中：" + ("請保持安靜，讓麥克風聽節拍器" if mode == "speaker" else "跟著每一拍撥一下弦（或拍手）")
        if act == "stop":
            qz.stop()
            return "節拍器停止（譜保留著）"
        if act == "calibrate":
            shift = qz.recalibrate()
            return "還需要至少 3 個音才能校正" if shift is None else f"已校正：格子位置移動 {shift:+.0f} ms"
        if act == "clear":
            qz.notes = []
            qz.version += 1
            return "已清除譜"
        return "?"

    def handle_clicks():
        """處理網頁的滑鼠指令：彈奏中→固定目前這個音；沒在彈→鎖定食指位置；也可以解除鎖定、清除紀錄"""
        nonlocal history, anchor_last
        while not CMDS.empty():
            cmd = CMDS.get_nowait()
            if cmd.get("rec"):                       # 先看 rec：「錄製＋節拍器」的指令兩個欄位都有
                cmd["reply"] = handle_rec(cmd)
                cmd["event"].set()
                continue
            if cmd.get("metro"):
                cmd["reply"] = handle_metro(cmd)
                cmd["event"].set()
                continue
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
                    history = (history + tracker.phrase())[-TAB_LEN:]
                tracker.set_start(fr if fr > 0 else 1)
                tracker.set_anchor(fr if fr > 0 else 1)
                anchor_last = frame_no
                gate.new_phrase()
                cmd["reply"] = f"下一段從這裡開始{lock}"
            cmd["event"].set()

    def make_diag(fr):
        """診斷：麥克風這一刻聽到什麼、為什麼還沒換成這個音"""
        tu = det.tuner
        d = {"snr": int(min(60, max(0, round(tu.snr_db())))), "ap": round(tu.raw_ap, 2), "raw": None, "cur": None, "why": ""}
        if tu.raw_f is not None:
            d["raw"] = midi_name(int(round(69 + 12 * np.log2(tu.raw_f / 440.0))))[0]
        if gate.cur is not None:
            d["cur"] = midi_name(gate.cur)[0]
        if tu.why:
            d["why"] = tu.why
        elif fr.rejected:
            d["why"] = fr.rejected
        elif fr.m is not None and fr.m != gate.cur and fr.live:
            d["why"] = gate.wait_reason()
        elif fr.m is not None and fr.m == gate.cur and tu.raw_f is not None and d["raw"] != d["cur"]:
            d["why"] = "和目前的音差不到 75 cents（遲滯），還算同一個音"
        elif fr.state == "hold":
            d["why"] = "保留顯示上一個音"
        return d

    def save_recording():
        sc = score_info() if qz.notes else None
        meta = REC.stop(sc, qz.t0 if sc else None)
        rec_saved["meta"], rec_saved["ver"] = meta, rec_saved["ver"] + 1
        rec_saved["stop_at"] = None
        extra = "、含樂譜" if meta["has_score"] else ""
        msg = f"已儲存「{meta['name']}」（{meta['duration']:.1f} 秒、{meta['notes']} 個音{extra}）"
        if DEBUG:
            print(f"{'':9}[錄製] {msg}")
        return msg

    def handle_rec(cmd):
        """錄製指令：開始（可同時開節拍器＋預備拍）、停止（可錄到小節結束）、刪除"""
        act = cmd["rec"]
        now_audio = det.n * T.HOP / T.SR
        if act == "start":
            if REC.active:
                return "已經在錄了"
            msg = "開始錄製（聲音＋畫面＋樂譜）"
            if isinstance(cmd.get("metro"), dict):
                # 和節拍器用同一個時間基準：錄音從預備拍第一聲之前就開始，前面一定有完整的預備小節
                p = cmd["metro"]
                handle_metro({"metro": "start", "params": p, "recv": cmd["recv"]})
                bars = int(p.get("countin", 1))
                msg = f"開始錄製：先 {bars} 小節預備拍，第 {bars + 1} 小節開始彈"
            REC.start(now_audio, str(cmd.get("name", "")))
            rec_saved["stop_at"] = None
            return msg
        if act == "stop":
            if not REC.active:
                return "現在沒有在錄"
            if cmd.get("align") and qz.running:
                # 錄到這一小節結束才存（多 0.3 秒讓最後一拍的聲音收完整）
                bar = qz.step * qz.per_bar
                k = int(np.ceil((now_audio - qz.t0) / bar - 1e-6))
                stop_at = qz.t0 + max(k, 1) * bar + 0.3
                if stop_at - now_audio > 0.35:
                    rec_saved["stop_at"] = stop_at
                    return f"會錄到這一小節結束（再 {stop_at - now_audio:.1f} 秒）才存檔"
            return save_recording()
        if act == "delete":
            rid = str(cmd.get("id", ""))
            name = next((m["name"] for m in REC.list() if m["id"] == rid), rid)
            if REC.delete(rid):
                rec_saved["ver"] += 1
                rec_saved["meta"] = None
                return f"已刪除「{name}」"
            return "刪不掉：可能正在錄這一筆，或檔案已經不在了"
        return "?"

    def rec_info():
        now = det.n * T.HOP / T.SR
        left = None if rec_saved["stop_at"] is None else max(0.0, rec_saved["stop_at"] - now)
        return {"on": REC.active, "secs": round(REC.elapsed(now), 1),
                "saved": rec_saved["meta"], "ver": rec_saved["ver"],
                "stopping": None if left is None else round(left, 1)}

    def calib_info():
        return {"active": cal.active, "id": cal_id, "result": cal.result}

    def idle_publish(rms):
        publish(rms, start_hand=None if tracker.notes else tracker.start_hand, gate=gate,
                knocks=knocks, anchor=anchor_info(), history=history, tracker=tracker, score=score_info(),
                diag=diag, calib=calib_info(), rec=rec_info())

    for block in blocks:
        if REC.active and frame_no % 2 == 0:            # 約每 0.1 秒記一筆畫面
            with LOCK:
                snap = dict(STATE)
            REC.snapshot(det.n * T.HOP / T.SR, snap)
        frame_no += 1
        t_now = frame_no * T.HOP / T.SR
        handle_clicks()
        if tracker.anchor is not None and frame_no - anchor_last > anchor_frames:
            tracker.set_anchor(None)                 # 太久沒在鎖定的把位彈 → 自動解除
            if DEBUG:
                print(f"{t_now:7.2f}s [解除] 食指鎖定（{int(ANCHOR_SEC)} 秒沒在那個把位彈）")
        fr = det.push(block)
        REC.write(block)
        if REC.active and rec_saved["stop_at"] is not None and det.n * T.HOP / T.SR >= rec_saved["stop_at"]:
            save_recording()                             # 錄到小節結束了 → 存檔
        block_wall = time.monotonic()
        diag = make_diag(fr)
        if cal.push(block, det.n * T.HOP / T.SR) is not None:      # 延遲校正量完了
            cal_id += 1
            if DEBUG:
                print(f"{t_now:7.2f}s [延遲] {cal.result['msg']}")
        if fr.released:
            qz.on_release(fr.release_time if fr.release_time is not None else fr.t)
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
            pl = tracker.placements[-1] if tracker.placements else None
            qz.on_note(fr.onset_time, fr.new, pl.string if pl else None, pl.fret if pl else None)
            REC.note(fr.onset_time, midi_name(fr.new)[0], fr.new, pl.string if pl else None, pl.fret if pl else None)
            if qz.running and not calib_done and len(qz.notes) >= 6:
                shift = qz.recalibrate(6)                # 前 6 個音彈完，自動校正一次延遲
                calib_done = True
                if DEBUG and shift is not None:
                    print(f"{t_now:7.2f}s [校正] 格子位置移動 {shift:+.0f} ms")
            if DEBUG and qz.running and qz.notes:
                n = qz.notes[-1]
                print(f"{'':9}[節奏] 第 {n.q // qz.per_bar + 1} 小節第 {n.q % qz.per_bar + 1} 格，偏差 {n.offset_ms:+.0f} ms")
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
                anchor=anchor_info(), score=score_info(), diag=diag, calib=calib_info(), rec=rec_info())


def mic_blocks(device, stop=None):
    import sounddevice as sd
    with sd.InputStream(samplerate=T.SR, channels=1, blocksize=T.HOP,
                        device=device, dtype="float32") as stream:
        while not (stop and stop()):
            block, _ = stream.read(T.HOP)
            yield block[:, 0]


def alsa_device() -> str | None:
    """找錄音裝置，回傳 plughw:卡,裝置（plughw 會自動轉取樣率和聲道數）；找不到回傳 None
    優先 USB 麥克風；其次 UAC2 Gadget（UNO Q 當電腦的 USB 音效卡：電腦播給「UNO Q Audio」的聲音）；
    UNO Q 內建的 Imola 音效晶片沒有麥克風，不用"""
    return alsa_auto(alsa_list())


def raw_blocks(f):
    """從檔案／管線讀 16-bit 單聲道 PCM（T.SR Hz），每次 HOP 個樣本"""
    need = T.HOP * 2
    buf = b""
    while True:
        chunk = f.read(need - len(buf))
        if not chunk:
            return
        buf += chunk
        if len(buf) == need:
            yield np.frombuffer(buf, np.int16).astype(np.float32) / 32768
            buf = b""


def alsa_blocks(device, stop=None, status=None):
    """用 arecord 收音（UNO Q 等 Linux 板子：不用裝 PortAudio／sounddevice）。
    arecord 結束時（例如電腦還沒開始送聲音給 UNO Q Audio）自動重開，不會讓聽音停掉。
    device 是 None／"auto" 時每次重開都重新找（中途插上 USB 麥克風也會用到）；
    stop() 變成 True 就結束（網頁上換麥克風）；status(msg) 回報收不到聲音"""
    import subprocess
    stop = stop or (lambda: False)
    status = status or (lambda msg: None)
    auto = device in (None, "auto")
    fails, last = 0, None
    while not stop():
        dev = alsa_device() if auto else device
        if dev is None:
            fails += 1
            status("找不到錄音裝置：請插上 USB 麥克風，或把 UNO Q 用 USB 接電腦（UNO Q Audio）")
            if fails in (1, 10) or fails % 60 == 0:
                print("[找不到錄音裝置：請插上 USB 麥克風，或把 UNO Q 用 USB 接電腦]", flush=True)
            time.sleep(1.0)
            continue
        if dev != last:
            print(f"麥克風（ALSA）：{dev}", flush=True)
            last = dev
        cmd = ["arecord", "-q", "-D", dev, "-f", "S16_LE", "-r", str(T.SR), "-c", "1", "-t", "raw",
               "--buffer-time=200000"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

        switched = []

        def watch(p=p, dev=dev):                # 換麥克風時 arecord 可能正卡在等聲音：直接結束它
            k = 0
            while p.poll() is None:
                if stop():
                    p.kill()
                    return
                k += 1
                if auto and k % 30 == 0 and alsa_device() not in (None, dev):   # 自動模式：插上 USB 麥克風就換過去
                    switched.append(1)
                    p.kill()
                    return
                time.sleep(0.1)
        threading.Thread(target=watch, daemon=True).start()
        got = 0
        try:
            for block in raw_blocks(p.stdout):
                if got == 0:
                    status("")
                got += 1
                yield block
                if stop():
                    return
        finally:
            p.kill()
            p.wait()
        if stop():
            return
        if switched:
            continue
        if got > 20:
            fails = 0
            print("[收音中斷，自動重開 arecord]", flush=True)
        else:
            fails += 1
            status("還收不到聲音" + ("：電腦有在播給「UNO Q Audio」嗎？" if "gadget" in alsa_card_name(dev) else ""))
            if fails in (1, 10) or fails % 60 == 0:
                print(f"[還收不到聲音（第 {fails} 次重試）：電腦有在播給「UNO Q Audio」嗎？]", flush=True)
        time.sleep(1.0)


def alsa_card_name(dev: str) -> str:
    """plughw:1,0 → 那張卡在 arecord -l 裡的名稱（小寫），找不到回傳空字串"""
    for o in alsa_list():
        if o["id"] == dev:
            return "gadget" if o["gadget"] else o["name"].lower()
    return ""


def stdin_blocks():
    """從標準輸入讀聲音（例：arecord ... | docker run -i ... fretboard.py --stdin）"""
    import sys
    print(f"從標準輸入讀聲音：16-bit 單聲道 {T.SR} Hz")
    yield from raw_blocks(sys.stdin.buffer)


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


def click_sound(sr=T.SR, accent=False):
    """節拍器的拍點聲：很短的雜訊敲擊（不是純音，麥克風收到也不會被當成音）"""
    n = int(0.03 * sr)
    rng = np.random.default_rng(1 if accent else 2)
    x = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.004 * sr))
    return (x * (0.25 if accent else 0.15)).astype(np.float32)


def demo_rhythm_blocks():
    """節奏示範：90 BPM、最小 8 分音符；1 小節預備拍（拍點聲也錄進去）＋小星星（每個音有 ±40 ms 的人為誤差）"""
    bpm, sub, beats = 90, 8, 4
    step, beat = 60 / bpm * 4 / sub, 60 / bpm
    star = [(60, 2), (60, 2), (67, 2), (67, 2), (69, 2), (69, 2), (67, 4),
            (65, 2), (65, 2), (64, 2), (64, 2), (62, 2), (62, 2), (60, 4)]
    t0 = beats * beat
    total = t0 + sum(d for _, d in star) * step + 3.0
    loop = 0
    while True:
        rng = np.random.default_rng(loop)
        sig = np.zeros(int(T.SR * total), np.float32)
        for k in range(int((total - 3.0) / beat)):            # 拍點聲（預備拍＋整首）
            c = click_sound(accent=k % beats == 0)
            i = int(k * beat * T.SR)
            sig[i:i + len(c)] += c
        q = 0
        for k, (m, d) in enumerate(star):
            t = t0 + q * step + rng.uniform(-0.04, 0.04)
            p = T.pluck(440 * 2 ** ((m - 69) / 12), d * step + 0.05, seed=m + k) * 0.3
            i = int(t * T.SR)
            sig[i:i + len(p)] = sig[i:i + len(p)] * 0.2 + p[:len(sig) - i]
            q += d
        CMDS.put({"metro": "start_rel", "bpm": bpm, "sub": sub, "beats": beats, "t0_rel": t0,
                  "event": threading.Event(), "reply": None})
        yield from realtime(sig, loop=False)
        loop += 1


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
.metro{margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 20px;
  display:flex;flex-wrap:wrap;gap:14px 22px;align-items:center;font-size:15px}
.metro label{display:flex;align-items:center;gap:6px;color:var(--mute)}
.metro input[type=number]{width:64px;font:inherit;padding:3px 6px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink)}
.metro select{font:inherit;padding:3px 6px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink)}
.go{font:inherit;font-size:15px;font-weight:600;padding:6px 18px;border-radius:10px;border:none;background:var(--ok);color:#fff;cursor:pointer}
.go.on{background:var(--hit)}
.dots{display:flex;gap:8px}.dots span{width:18px;height:18px;border-radius:50%;background:var(--line);transition:background .05s}
.dots span.lit{background:var(--ok)}.dots span.lit.acc{background:var(--hit)}
#mstat{color:var(--mute);font-size:13px}
.reccard{margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 20px;
  display:flex;flex-direction:column;gap:10px;font-size:15px}
.reccard .row2{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
.reccard label{display:flex;align-items:center;gap:6px;color:var(--mute)}
.reccard input[type=text]{font:inherit;padding:3px 8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);width:180px}
.reccard select{font:inherit;padding:3px 6px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);max-width:420px}
.recbtn{font:inherit;font-size:15px;font-weight:600;padding:6px 16px;border-radius:10px;border:none;background:#c0392b;color:#fff;cursor:pointer}
.recbtn.on{animation:blink 1s steps(2) infinite}@keyframes blink{50%{opacity:.55}}
.reccard a{color:var(--ok);font-size:13px}
.scorecard{margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:12px 16px}
#score{color:var(--ink);min-height:60px}
#score .playing,#score .playing path{fill:var(--hit)!important;stroke:var(--hit)}
.playbar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:4px 0 6px;font-size:14px;color:var(--mute)}
.playbar label{display:flex;align-items:center;gap:6px}
.playbar select{font:inherit;padding:2px 6px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink)}
#score svg{max-width:100%}
.tabcard{margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:12px 10px}
.tabtitle{font-size:14px;color:var(--mute);margin:0 0 4px 10px}
#fb{cursor:pointer}
.hint{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--mute);margin:6px 10px 0}
#toast{color:var(--ok);font-weight:600;transition:opacity .3s}
#unlock,.btn{font:inherit;font-size:13px;padding:3px 10px;border-radius:8px;border:1px solid var(--ok);
  background:transparent;color:var(--ok);cursor:pointer}
.mic select{font:inherit;padding:2px 6px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);max-width:420px}
.mic button{font:inherit;padding:1px 8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink);cursor:pointer}
#micmsg.bad{color:var(--hit)}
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
    <div class="row status mic" id="microw" style="display:none"><label>麥克風 <select id="micsel"></select></label>
      <button id="micref" title="重新整理麥克風清單（插拔麥克風後按）">↻</button><span id="micmsg"></span></div>
    <div class="row status" id="diag" style="font-size:13px"></div>
  </div>
</section>
<section class="metro">
  <button id="mgo" class="go">▶ 開始節拍器</button>
  <label>速度 <input id="bpm" type="number" min="40" max="220" value="80"> BPM</label>
  <label>最小單位 <select id="sub"><option value="4">4 分音符</option><option value="8" selected>8 分音符</option><option value="16">16 分音符</option></select></label>
  <label>預備拍 <select id="countin"><option value="1" selected>1 小節</option><option value="2">2 小節</option></select></label>
  <label>拍號 <select id="beats"><option value="4" selected>4/4</option><option value="3">3/4</option><option value="2">2/4</option></select></label>
  <label><input id="subtick" type="checkbox"> 細分拍也響</label>
  <label>音量 <input id="mvol" type="range" min="0" max="100" value="60" style="width:80px"></label>
  <div class="dots" id="dots"></div>
  <span id="mstat">先按開始，聽 1 小節預備拍後再彈；建議戴耳機或把音量調小</span>
  <label>延遲 <input id="lat" type="number" step="5" value="0" style="width:64px"> ms</label>
  <label><select id="calmode"><option value="speaker">讓麥克風聽節拍器（喇叭）</option><option value="pluck">跟著拍子撥弦／拍手（戴耳機）</option></select></label>
  <button id="calgo" class="btn">自動測量延遲</button>
  <button id="mcal" class="btn">用剛彈的音微調</button>
  <label>斷音 <select id="relmode"><option value="easy" selected>容易斷</option><option value="normal">一般</option><option value="hard">不容易斷</option></select></label>
</section>
<section class="reccard">
  <div class="row2">
    <button id="recgo" class="recbtn">● 開始錄製</button>
    <label>名稱 <input id="recname" type="text" placeholder="（可不填，預設用時間）"></label>
    <label><input id="recmetro" type="checkbox" checked> 錄製時開節拍器（含預備拍）</label>
    <label><input id="recalign" type="checkbox" checked> 停止時錄到小節結束</label>
  </div>
  <div class="row2"><span id="recstat" style="color:var(--mute);font-size:13px">錄製會存下：麥克風的原始聲音、畫面（音名、指板、TAB）、樂譜（有開節拍器時）。
  開節拍器時，錄音從預備拍第一聲之前就開始，前面一定有完整的預備小節。</span></div>
  <div class="row2">
    <label>錄音紀錄 <select id="recsel"><option value="">（還沒有錄音）</option></select></label>
    <button id="recref" class="btn">重新整理</button>
    <label><input id="rpaudio" type="checkbox" checked> 原始錄音</label>
    <label><input id="rpscore" type="checkbox" checked> 樂譜合成</label>
    <button id="rpgo" class="go">▶ 回放錄音</button>
    <button id="recdel" class="btn" style="border-color:#c0392b;color:#c0392b">刪除</button>
    <span id="rpstat" style="color:var(--mute);font-size:13px"></span>
  </div>
  <div class="row2">
    <label>原聲音量 <input id="rva" class="rv" type="range" min="0" max="300" value="100" style="width:110px"> <span id="rvav">100%</span></label>
    <label>樂譜音量 <input id="rvs" class="rv" type="range" min="0" max="300" value="100" style="width:110px"> <span id="rvsv">100%</span></label>
    <label>節拍器聲 <input id="rvc" class="rv" type="range" min="0" max="300" value="60" style="width:110px"> <span id="rvcv">60%</span></label>
    <button id="rpexp" class="btn">⬇ 照這個設定輸出 WAV</button>
    <span id="reclinks"></span>
  </div>
</section>
<section class="board"><svg id="fb" viewBox="0 0 1200 250" role="img" aria-label="吉他指板"></svg>
<div class="hint"><span>滑鼠：彈奏中點空心圓 → 固定目前的音，並把食指鎖定在那一格；沒在彈時點任一格 → 鎖定食指位置。
在鎖定的把位彈音就一直有效，太久沒在那裡彈才自動解除。</span>
<span><button id="unlock" style="display:none">解除鎖定</button> <span id="toast"></span></span></div></section>
<section class="scorecard"><div class="tabtitle" style="display:flex;justify-content:space-between;align-items:center">
<span>樂譜（跟著節拍器寫，吉他記譜：比實際音高高八度）<span id="scoreinfo"></span></span>
<button id="clearScore" class="btn">清除譜</button></div>
<div class="playbar"><button id="pgo" class="go" disabled>▶ 回放</button>
  <label>速度 <select id="pspeed"><option value="0.5">0.5 倍</option><option value="0.75">0.75 倍</option><option value="1" selected>原速</option></select></label>
  <label><input id="pclick" type="checkbox" checked> 加節拍器聲</label>
  <label>音量 <input id="pvol" type="range" min="0" max="300" value="100" style="width:110px"> <span id="pvolv">100%</span></label>
  <span id="pstat">譜出現後就可以回放，聽聽看讀出來的音和節奏對不對</span></div>
<div id="score"></div></section>
<section class="tabcard"><div class="tabtitle" style="display:flex;justify-content:space-between;align-items:center">
<span>最近彈的音（TAB 譜，最多 48 個）<span id="tabcount"></span>：後面的音出現後，前面的位置可能被修正</span>
<button id="clearTab" class="btn">清除紀錄</button></div>
<svg id="tab" viewBox="0 0 1200 180" role="img" aria-label="TAB 譜"></svg></section>
</main>
<script src="/abcjs.js"></script>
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
// ---- 節拍器：Web Audio 排程（每 25 ms 往後排 120 ms），拍點聲用很短的雜訊敲擊 ----
let ac=null, mOn=false, nextT=0, tick=0, timer=null, mParams=null;
function noiseBuf(){
  const n=Math.floor(ac.sampleRate*0.03), b=ac.createBuffer(1,n,ac.sampleRate), d=b.getChannelData(0);
  for(let i=0;i<n;i++)d[i]=(Math.random()*2-1)*Math.exp(-i/(ac.sampleRate*0.004));
  return b;
}
let nb=null;
function click(t,kind){             // kind: 0=小節第一拍 1=一般拍 2=細分拍
  const src=ac.createBufferSource();src.buffer=nb;
  const bp=ac.createBiquadFilter();bp.type="bandpass";bp.frequency.value=[3800,2600,2200][kind];bp.Q.value=1.5;
  const g=ac.createGain();g.gain.value=($("mvol").value/100)*[1.0,0.6,0.25][kind]*2.5;
  src.connect(bp).connect(g).connect(ac.destination);src.start(t);
}
function buildDots(n){const d=$("dots");d.innerHTML="";for(let i=0;i<n;i++)d.appendChild(document.createElement("span"))}
function flash(beat,isCount,bar,bars){
  const ds=$("dots").children;for(let i=0;i<ds.length;i++)ds[i].className="";
  const el=ds[beat];if(el)el.className="lit"+(beat===0?" acc":"");
  if(isCount!==undefined)$("mstat").textContent=isCount?`預備拍${bars>1?` 第 ${bar+1}/${bars} 小節`:""} ${beat+1}…`:"彈奏中，跟著拍子彈";
}
function scheduler(){
  const {bpm,sub,beats}=mParams, ticksPerBeat=Math.max(1,sub/4), dt=60/bpm/ticksPerBeat;
  while(nextT<ac.currentTime+0.12){
    const inBeat=tick%ticksPerBeat, beat=Math.floor(tick/ticksPerBeat)%beats, isBeat=inBeat===0;
    const bars=mParams.countin||1, counting=tick<ticksPerBeat*beats*bars, bar=Math.floor(tick/(ticksPerBeat*beats));
    if(isBeat)click(nextT,beat===0?0:1);else if($("subtick").checked)click(nextT,2);
    if(isBeat){const b=beat,c=counting,br=bar,w=(nextT-ac.currentTime)*1000;setTimeout(()=>flash(b,c,br,bars),Math.max(0,w))}
    nextT+=dt;tick++;
  }
}
async function startMetro(recName){
  // recName 有值＝錄製時一起開：用同一個指令讓 Python 同時開始錄音和節拍器（時間基準一致）
  ac=ac||new (window.AudioContext||window.webkitAudioContext)();await ac.resume();nb=nb||noiseBuf();
  mParams={bpm:+$("bpm").value||80,sub:+$("sub").value,beats:+$("beats").value,countin:+$("countin").value||1};
  buildDots(mParams.beats);
  const lead=0.2;nextT=ac.currentTime+lead;tick=0;
  const p={bpm:mParams.bpm,sub:mParams.sub,beats:mParams.beats,lead_ms:lead*1000,
           latency_ms:+$("lat").value||0,countin:mParams.countin};
  if(recName!==undefined)await post({rec:"start",name:recName,metro:p});
  else await post(Object.assign({metro:"start"},p));
  timer=setInterval(scheduler,25);scheduler();mOn=true;
  $("mgo").textContent="■ 停止";$("mgo").classList.add("on");
}
async function stopMetro(){
  clearInterval(timer);mOn=false;$("mgo").textContent="▶ 開始節拍器";$("mgo").classList.remove("on");
  $("mstat").textContent="已停止，譜保留著";await post({metro:"stop"});
}
$("mgo").addEventListener("click",()=>mOn?stopMetro():startMetro());
$("mcal").addEventListener("click",()=>post({metro:"calibrate"}));

// ---- 延遲自動測量：節拍器打 8 下（100 BPM），Python 量麥克風收到的時間差 ----
let calBusy=false, calSeen=null;
try{const v=localStorage.getItem("micLatencyMs");if(v!==null)$("lat").value=v}catch(e){}   // 上次量到的延遲
$("lat").addEventListener("change",()=>{try{localStorage.setItem("micLatencyMs",$("lat").value)}catch(e){}});
async function startCalib(){
  if(calBusy)return;
  if(mOn)await stopMetro();
  ac=ac||new (window.AudioContext||window.webkitAudioContext)();await ac.resume();nb=nb||noiseBuf();
  const bpm=100, beats=8, lead=0.3, dt=60/bpm, t0=ac.currentTime+lead, mode=$("calmode").value;
  buildDots(4);
  for(let k=0;k<beats;k++){
    const t=t0+k*dt;click(t,0);                          // 每一拍都用最清楚的重拍聲
    setTimeout(()=>{flash(k%4);$("mstat").textContent=`測量延遲中… 第 ${k+1}/${beats} 拍`+(mode==="speaker"?"（請保持安靜）":"（跟著拍子撥弦）")},
               Math.max(0,(t-ac.currentTime)*1000));
  }
  calBusy=true;$("calgo").disabled=true;
  await post({metro:"calib_start",bpm,beats,lead_ms:lead*1000,mode});
  setTimeout(()=>{if(calBusy){calBusy=false;$("calgo").disabled=false;$("mstat").textContent="測量逾時，請再試一次"}},(lead+beats*dt+3)*1000);
}
function onCalib(c){
  if(!c)return;
  if(calSeen===null){calSeen=c.id;return}              // 打開網頁時已經有的舊結果不算
  if(c.id===calSeen||!c.result)return;
  calSeen=c.id;calBusy=false;$("calgo").disabled=false;
  const r=c.result;
  if(r.ok){
    $("lat").value=r.latency_ms;try{localStorage.setItem("micLatencyMs",r.latency_ms)}catch(e){}
    $("mstat").textContent=r.msg+"，已套用到延遲（下次開始節拍器生效）";
  }else $("mstat").textContent=r.msg;
  toast(r.msg);
}
$("calgo").addEventListener("click",startCalib);
// ---- 斷音模式：止音（聲音突然變小）多敏感、同一個音重撥多容易分開 ----
try{const v=localStorage.getItem("releaseMode");if(v){$("relmode").value=v}}catch(e){}
$("relmode").addEventListener("change",()=>{try{localStorage.setItem("releaseMode",$("relmode").value)}catch(e){};
  post({metro:"release_mode",value:$("relmode").value})});
setTimeout(()=>fetch("/pin",{method:"POST",headers:{"Content-Type":"application/json"},   // 打開網頁時同步一次（不跳提示）
  body:JSON.stringify({metro:"release_mode",value:$("relmode").value})}),500);
$("clearScore").addEventListener("click",()=>post({metro:"clear"}));
buildDots(4);

// ---- 回放：把譜上的音符依記下來的節奏合成出來（Web Audio，不需要網路）----
let lastScore=null, playing=null;
function pluckWave(ctx){            // 撥弦的音色：基頻＋遞減的泛音
  const n=16, re=new Float32Array(n), im=new Float32Array(n);
  for(let k=1;k<n;k++)im[k]=Math.pow(k,-1.3)*(k===2?1.2:1);
  return ctx.createPeriodicWave(re,im);
}
function playNote(ctx,dest,t,midi,dur){
  const f=440*Math.pow(2,(midi-69)/12);
  const o=ctx.createOscillator();o.setPeriodicWave(ctx._pw||(ctx._pw=pluckWave(ctx)));o.frequency.value=f;
  const lp=ctx.createBiquadFilter();lp.type="lowpass";lp.frequency.setValueAtTime(Math.min(8000,f*12),t);
  lp.frequency.exponentialRampToValueAtTime(Math.min(4000,f*4),t+Math.max(0.05,dur));
  const g=ctx.createGain();g.gain.setValueAtTime(0.0001,t);g.gain.exponentialRampToValueAtTime(0.6,t+0.004);
  g.gain.exponentialRampToValueAtTime(0.15,t+Math.max(0.01,dur));             // 撥弦後慢慢衰減
  g.gain.exponentialRampToValueAtTime(0.0001,t+dur+0.06);                     // 下一個音／放開時止音
  o.connect(lp).connect(g).connect(dest);o.start(t);o.stop(t+dur+0.08);
  return o;
}
function outChain(ctx){
  // 柔性限幅 → 喇叭；回傳入口。|x|≤0.6 完全不改（100% 就是原本的音量），
  // 超過才平滑地壓到 1 以下：音量開到 300%、好幾個聲音疊在一起也不會破音。
  // （不用 DynamicsCompressor：它會自動加 makeup gain，原聲會被放大約 1.5 倍）
  const R=4, K=0.6, N=8193, curve=new Float32Array(N);
  for(let i=0;i<N;i++){const x=(i/(N-1)*2-1)*R, a=Math.abs(x);
    curve[i]=Math.sign(x)*(a<=K?a:K+(1-K)*Math.tanh((a-K)/(1-K)))}
  const pre=ctx.createGain();pre.gain.value=1/R;          // WaveShaper 只吃 -1～1，先縮小再查表
  const soft=ctx.createWaveShaper();soft.curve=curve;
  pre.connect(soft).connect(ctx.destination);
  return pre;
}
function schedulePlayback(ctx,sc,t0,speed,withClick,out){
  // 回傳每個記號的開始時間（秒），讓畫面跟著標顏色
  // out={notes,click}：音符和節拍器聲各自送到指定的音量節點（回放錄音、輸出用）；沒給就用樂譜卡片的音量
  const step=60/sc.bpm*4/sc.sub/speed, play=sc.play, times=[], nodes=[];
  let master=null, noteDest, clickDest;
  if(out){noteDest=out.notes;clickDest=out.click}
  else{master=ctx.createGain();master.gain.value=(+($("pvol")?$("pvol").value:100))/100;
    master.connect(outChain(ctx));noteDest=clickDest=master}
  for(let i=0;i<play.length;i++){
    const [st,du,midi,cont]=play[i];times.push(t0+st*step);
    if(midi<0||cont)continue;
    if(!(ctx instanceof OfflineAudioContext)&&t0+st*step<ctx.currentTime-0.01)continue;   // 已經過去的音不排
    let total=du;for(let j=i+1;j<play.length&&play[j][3]===1;j++)total+=play[j][1];   // 連結線：合成一個長音
    nodes.push(playNote(ctx,noteDest,t0+st*step,midi,total*step));
  }
  if(withClick){
    const last=play.length?play[play.length-1][0]+play[play.length-1][1]:0, perBeat=sc.sub/4;
    for(let q=0;q<last;q+=perBeat){
      const src=ctx.createBufferSource();src.buffer=nb;const bp=ctx.createBiquadFilter();bp.type="bandpass";
      bp.frequency.value=(q/perBeat)%sc.beats===0?3800:2600;const g=ctx.createGain();g.gain.value=0.8;
      src.connect(bp).connect(g).connect(clickDest);src.start(t0+q*step);nodes.push(src);
    }
  }
  return {times,nodes,master,end:t0+(play.length?(play[play.length-1][0]+play[play.length-1][1])*step:0)+0.3};
}
function marks(){return [...document.querySelectorAll("#score .abcjs-note, #score .abcjs-rest")]}
async function startPlay(){
  if(!lastScore||!lastScore.play||!lastScore.play.length)return;
  ac=ac||new (window.AudioContext||window.webkitAudioContext)();await ac.resume();nb=nb||noiseBuf();
  const sc=lastScore, speed=+$("pspeed").value, t0=ac.currentTime+0.15;
  const {times,nodes,master,end}=schedulePlayback(ac,sc,t0,speed,$("pclick").checked);
  playing={sc,times,nodes,master,end,idx:-1,els:marks()};
  $("pgo").textContent="■ 停止";$("pgo").classList.add("on");
  requestAnimationFrame(playLoop);
}
function stopPlay(manual){
  if(!playing)return;
  if(manual)playing.nodes.forEach(n=>{try{n.stop()}catch(e){}});      // 手動停止：只停掉回放排好的聲音
  playing.els.forEach(e=>e.classList.remove("playing"));playing=null;
  $("pgo").textContent="▶ 回放";$("pgo").classList.remove("on");$("pstat").textContent=manual?"已停止":"回放結束";
}
function playLoop(){
  if(!playing||!ac)return;
  const now=ac.currentTime;
  if(now>playing.end){stopPlay();return}
  let i=playing.idx;while(i+1<playing.times.length&&playing.times[i+1]<=now)i++;
  if(i!==playing.idx){
    playing.els.forEach(e=>e.classList.remove("playing"));
    if(playing.els[i])playing.els[i].classList.add("playing");
    playing.idx=i;
    const [st,du,midi,cont,s,f]=playing.sc.play[i], perBar=playing.sc.sub*playing.sc.beats/4;
    $("pstat").textContent=`第 ${Math.floor(st/perBar)+1} 小節第 ${st%perBar+1} 格`;
    if(midi>=0){                       // 在上方和指板上顯示正在播的音
      const NN=["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"],SO=["Do","Do#","Re","Re#","Mi","Fa","Fa#","Sol","Sol#","La","La#","Si"];
      $("note").textContent=NN[midi%12]+(Math.floor(midi/12)-1);$("sol").textContent=SO[midi%12];
      const cands=[];OPEN.forEach((o,k)=>{const fr=midi-o;if(fr>=0&&fr<=FRETS)cands.push([k+1,fr])});
      const pos=(s&&f!=null)?[s,f]:cands[0];
      drawDots(cands,pos,false);handG.innerHTML="";
      $("pos").textContent="回放中："+label(pos);$("alt").textContent="";$("app").className="";
    }
  }
  requestAnimationFrame(playLoop);
}
$("pgo").addEventListener("click",()=>playing?stopPlay(true):startPlay());

// ---- 錄製（Python 端存聲音＋畫面＋樂譜）----
let recOn=false, recVer=null;
let recMetro=false;                     // 這次的節拍器是錄製時一起開的（存檔後自動停）
$("recgo").addEventListener("click",async()=>{
  if(recOn){await post({rec:"stop",align:$("recalign").checked});return}
  if($("recmetro").checked){
    if(mOn){clearInterval(timer);mOn=false}            // 節拍器已經在跑 → 重新開始，讓預備拍和錄音對齊
    recMetro=true;await startMetro($("recname").value);
  }else{recMetro=false;await post({rec:"start",name:$("recname").value})}
});
function fmtTime(s){s=Math.max(0,Math.round(s));return String(Math.floor(s/60)).padStart(2,"0")+":"+String(s%60).padStart(2,"0")}
async function onRec(r){
  if(!r)return;
  recOn=r.on;
  $("recgo").textContent=!r.on?"● 開始錄製":(r.stopping!=null?`錄到小節結束…（${r.stopping.toFixed(1)} 秒）`:`■ 停止並儲存（${fmtTime(r.secs)}）`);
  $("recgo").classList.toggle("on",r.on);
  if(recVer===null){recVer=r.ver;return}
  if(r.ver!==recVer){                                   // 剛存好（或刪除）一筆
    recVer=r.ver;
    const m=r.saved;
    if(m&&recMetro&&mOn){recMetro=false;await stopMetro()}   // 錄製時一起開的節拍器，存檔後自動停
    if(m&&m.has_score){                                 // 把目前畫好的五線譜存成 SVG
      const svg=document.querySelector("#score svg");
      if(svg)await fetch("/pin",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({rec:"svg",id:m.id,svg:svg.outerHTML})});
    }
    await loadRecs(m?m.id:null);
    if(m)$("recstat").textContent=`已儲存「${m.name}」：${m.duration.toFixed(1)} 秒、${m.notes} 個音${m.has_score?"、含樂譜":""}（在 recordings/${m.id}）`;
  }
}
let recList=[];
async function loadRecs(selectId){
  try{recList=await (await fetch("/recordings")).json()}catch(e){recList=[]}
  const sel=$("recsel"), keep=selectId||sel.value;
  sel.innerHTML=recList.length?"":'<option value="">（還沒有錄音）</option>';
  recList.forEach(m=>{const o=document.createElement("option");o.value=m.id;
    o.textContent=`${m.name}｜${m.created.slice(5,16)}｜${m.duration.toFixed(1)} 秒｜${m.notes} 個音${m.has_score?`｜♪ ${m.bpm} BPM`:""}`;sel.appendChild(o)});
  if(keep&&recList.some(m=>m.id===keep))sel.value=keep;
  showRecLinks();
}
function showRecLinks(){
  const m=recList.find(x=>x.id===$("recsel").value);
  $("rpscore").disabled=!(m&&m.has_score);
  $("reclinks").innerHTML=m?`下載：<a href="/recordings/${m.id}/audio.wav" download="${m.id}.wav">聲音 WAV</a>`
    +(m.has_score?` · <a href="/recordings/${m.id}/score.abc" download="${m.id}.abc">樂譜 ABC</a> · <a href="/recordings/${m.id}/score.svg" download="${m.id}.svg">樂譜圖 SVG</a>`:""):"";
}
$("recsel").addEventListener("change",()=>{showRecLinks();resetDel()});
// ---- 刪除：按一次變成「確定刪除？」，3 秒內再按一次才真的刪 ----
let delArmed=null;
function resetDel(){clearTimeout(delArmed);delArmed=null;$("recdel").textContent="刪除"}
$("recdel").addEventListener("click",async()=>{
  const id=$("recsel").value;if(!id){toast("請先選一筆錄音");return}
  if(replay)stopReplay(true);
  if(!delArmed){
    const m=recList.find(x=>x.id===id);
    $("recdel").textContent=`確定刪除「${m?m.name:id}」？`;
    delArmed=setTimeout(resetDel,3000);return;
  }
  resetDel();
  await post({rec:"delete",id});
  await loadRecs();
});
$("recref").addEventListener("click",()=>loadRecs());
loadRecs();

// ---- 回放錄音：原始錄音／樂譜合成／節拍器聲各自的音量（播放中可以調）；畫面照當時的快照重現 ----
let replay=null;
function mixVol(k){                     // 0～3：勾選框關掉就是 0
  if(k==="a"&&!$("rpaudio").checked)return 0;
  if(k==="s"&&(!$("rpscore").checked||$("rpscore").disabled))return 0;
  return +$("rv"+k).value/100;
}
function mixGraph(ctx){                 // 三軌 → 各自的音量 → 同一個限幅器 → 喇叭／輸出檔
  const bus=outChain(ctx), g={};
  for(const k of ["a","s","c"]){g[k]=ctx.createGain();g[k].gain.value=mixVol(k);g[k].connect(bus)}
  return g;
}
function syncMix(){
  for(const k of ["a","s","c"])$("rv"+k+"v").textContent=$("rv"+k).value+"%";
  if(replay&&ac)for(const k of ["a","s","c"])replay.g[k].gain.setTargetAtTime(mixVol(k),ac.currentTime,0.03);
  try{localStorage.setItem("replayMix",JSON.stringify({a:$("rva").value,s:$("rvs").value,c:$("rvc").value}))}catch(e){}
}
try{const v=JSON.parse(localStorage.getItem("replayMix")||"null");if(v)for(const k of ["a","s","c"])if(v[k]!=null)$("rv"+k).value=v[k]}catch(e){}
document.querySelectorAll(".rv").forEach(e=>e.addEventListener("input",syncMix));
$("rpaudio").addEventListener("change",syncMix);$("rpscore").addEventListener("change",syncMix);
syncMix();
async function startReplay(){
  const id=$("recsel").value;if(!id){toast("請先選一筆錄音");return}
  if(playing)stopPlay(true);
  $("rpstat").textContent="載入中…";
  const ses=await (await fetch(`/recordings/${id}/session.json`)).json();
  ac=ac||new (window.AudioContext||window.webkitAudioContext)();await ac.resume();nb=nb||noiseBuf();
  const useAudio=$("rpaudio").checked, useScore=$("rpscore").checked&&!!ses.score;
  const nodes=[];
  // 原聲和樂譜都排進去（關掉的音量是 0），播放中勾選或拉音量都能即時生效
  const ab=await (await fetch(`/recordings/${id}/audio.wav`)).arrayBuffer();
  const audioBuf=await ac.decodeAudioData(ab);
  const t0=ac.currentTime+0.3, g=mixGraph(ac);
  {const src=ac.createBufferSource();src.buffer=audioBuf;src.connect(g.a);src.start(t0);nodes.push(src)}
  let times=null, els=[];
  if(ses.score){
    lastAbc=ses.score.abc;                            // 換成這筆錄音的譜
    ABCJS.renderAbc("score",ses.score.abc,{responsive:"resize",staffwidth:1100,paddingtop:0,paddingbottom:0,add_classes:true,
      foregroundColor:getComputedStyle(document.body).color});
    els=marks();
    const step=60/ses.score.bpm*4/ses.score.sub;
    times=ses.score.play.map(p=>t0+ses.score.offset+p[0]*step);
    $("scoreinfo").textContent=`（回放錄音「${ses.name}」的譜：${ses.score.bpm} BPM，最小 ${ses.score.sub} 分音符）`;
    const r=schedulePlayback(ac,ses.score,t0+ses.score.offset,1,true,{notes:g.s,click:g.c});nodes.push(...r.nodes);
  }
  replay={ses,t0,nodes,g,si:0,tab:null,els,times,mi:-1,end:t0+ses.duration+0.3};
  $("diag").textContent="診斷：（回放錄音中，畫面是當時錄下來的）";
  $("rpgo").textContent="■ 停止回放";$("rpgo").classList.add("on");
  $("rpstat").textContent=`回放「${ses.name}」：`+[useAudio?"原始錄音":null,useScore?"樂譜合成":null].filter(Boolean).join("＋")+(useAudio||useScore?"":"只有畫面");
  requestAnimationFrame(replayLoop);
}
function stopReplay(manual){
  if(!replay)return;
  if(manual)replay.nodes.forEach(n=>{try{n.stop()}catch(e){}});
  replay.els.forEach(e=>e.classList.remove("playing"));
  replay=null;lastAbc=null;                            // 回到即時畫面（譜會重畫成目前的）
  $("rpgo").textContent="▶ 回放錄音";$("rpgo").classList.remove("on");
  $("rpstat").textContent=manual?"已停止":"回放結束";
}
function replayLoop(){
  if(!replay||!ac)return;
  const now=ac.currentTime, rel=now-replay.t0, sn=replay.ses.snapshots;
  if(now>replay.end){stopReplay(false);return}
  let latest=null;
  while(replay.si<sn.length&&sn[replay.si][0]<=rel){
    const s=sn[replay.si][1];if(s.tab)replay.tab=s.tab;latest=s;replay.si++;
  }
  if(latest)update(Object.assign({},latest,{tab:replay.tab}),true);   // 畫面照當時的樣子
  if(replay.times){                                    // 譜上正在播的音符變紅
    let i=replay.mi;while(i+1<replay.times.length&&replay.times[i+1]<=now)i++;
    if(i!==replay.mi){replay.els.forEach(e=>e.classList.remove("playing"));if(replay.els[i])replay.els[i].classList.add("playing");replay.mi=i}
  }
  $("rpstat").textContent=`回放「${replay.ses.name}」 ${fmtTime(Math.max(0,rel))} / ${fmtTime(replay.ses.duration)}`;
  requestAnimationFrame(replayLoop);
}
$("rpgo").addEventListener("click",()=>replay?stopReplay(true):startReplay());
function wavBlob(buf){                  // 單聲道 16-bit PCM WAV
  const x=buf.getChannelData(0), n=x.length, sr=buf.sampleRate, dv=new DataView(new ArrayBuffer(44+n*2));
  const w=(o,t)=>{for(let i=0;i<t.length;i++)dv.setUint8(o+i,t.charCodeAt(i))};
  w(0,"RIFF");dv.setUint32(4,36+n*2,true);w(8,"WAVE");w(12,"fmt ");dv.setUint32(16,16,true);dv.setUint16(20,1,true);
  dv.setUint16(22,1,true);dv.setUint32(24,sr,true);dv.setUint32(28,sr*2,true);dv.setUint16(32,2,true);dv.setUint16(34,16,true);
  w(36,"data");dv.setUint32(40,n*2,true);
  for(let i=0;i<n;i++)dv.setInt16(44+2*i,Math.round(Math.max(-1,Math.min(1,x[i]))*32767),true);
  return new Blob([dv],{type:"audio/wav"});
}
let exporting=false;
async function exportMix(){
  const id=$("recsel").value;if(!id){toast("請先選一筆錄音");return}
  if(exporting)return;
  const va=mixVol("a"), vs=mixVol("s"), vc=mixVol("c");
  const ses=await (await fetch(`/recordings/${id}/session.json`)).json();
  const hasScore=!!ses.score;
  if(va===0&&(!hasScore||(vs===0&&vc===0))){toast("原聲和樂譜的音量都是 0（或沒勾），沒有聲音可以輸出");return}
  exporting=true;$("rpexp").disabled=true;$("rpexp").textContent="輸出中…";
  try{
    const sr=44100, oc=new OfflineAudioContext(1,Math.ceil((ses.duration+0.5)*sr),sr);
    nb=nb||(ac=ac||new (window.AudioContext||window.webkitAudioContext)(),noiseBuf());
    const g=mixGraph(oc);                 // 跟回放同一套音量和限幅器 → 聽到的就是輸出的
    if(va>0){
      const ab=await (await fetch(`/recordings/${id}/audio.wav`)).arrayBuffer();
      const src=oc.createBufferSource();src.buffer=await oc.decodeAudioData(ab);src.connect(g.a);src.start(0);
    }
    if(hasScore&&(vs>0||vc>0))schedulePlayback(oc,ses.score,ses.score.offset,1,vc>0,{notes:g.s,click:g.c});
    const out=await oc.startRendering();
    const pct=v=>Math.round(v*100);
    const base=(ses.name||id).replace(/[^\p{L}\p{N} ._-]/gu,"_");
    const fname=`${base}_原聲${pct(va)}_樂譜${hasScore?pct(vs):0}_節拍器${hasScore?pct(vc):0}.wav`;
    const a=document.createElement("a");a.href=URL.createObjectURL(wavBlob(out));a.download=fname;
    document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
    $("rpstat").textContent=`已輸出「${fname}」（${ses.duration.toFixed(1)} 秒，在瀏覽器的下載資料夾）`;
  }catch(e){console.error(e);toast("輸出失敗："+e.message)}
  finally{exporting=false;$("rpexp").disabled=false;$("rpexp").textContent="⬇ 照這個設定輸出 WAV"}
}
$("rpexp").addEventListener("click",exportMix);
$("pvol").addEventListener("input",()=>{             // 播放中也可以直接調
  const v=+$("pvol").value;$("pvolv").textContent=v+"%";
  if(playing&&ac)playing.master.gain.setTargetAtTime(v/100,ac.currentTime,0.03);
});

// ---- 樂譜：abcjs 把 ABC 記譜畫成五線譜（只在內容變了才重畫）----
let lastAbc=null;
function drawScore(sc){
  if(!sc||playing)return;              // 回放時譜先固定不動
  lastScore=sc;$("pgo").disabled=!(sc.play&&sc.play.length);
  const info=sc.n?`（${sc.n} 個音，${sc.bpm} BPM，最小 ${sc.sub} 分音符${sc.off!=null?`，和拍子平均差 ${sc.off} ms`:""}）`:"";
  $("scoreinfo").textContent=info;
  const abc=sc.abc||"";
  if(abc===lastAbc)return;lastAbc=abc;
  if(!abc){$("score").innerHTML='<span style="color:var(--mute);font-size:14px">按「開始節拍器」後跟著拍子彈，譜會出現在這裡</span>';return}
  if(window.ABCJS)ABCJS.renderAbc("score",abc,{responsive:"resize",staffwidth:1100,paddingtop:0,paddingbottom:0,add_classes:true,
    foregroundColor:getComputedStyle(document.body).color});
  else $("score").textContent=abc;
}
drawScore({abc:""});

let ignCount=0, knkCount=0;
function showDiag(g){
  if(!g)return;
  const heard=g.raw?`麥克風聽到 <b>${g.raw}</b>（比雜訊高 ${g.snr} dB、非週期性 ${g.ap}）`:`麥克風聽到：沒有明確音高（比雜訊高 ${g.snr} dB）`;
  const cur=g.cur?`目前採用 <b>${g.cur}</b>`:"目前沒有音";
  $("diag").innerHTML=`診斷：${heard}｜${cur}`+(g.why?`｜<span style="color:var(--hit)">${g.why}</span>`:"");
}
function update(d,fromReplay){
  const app=$("app");
  if(!fromReplay){onRec(d.rec);onCalib(d.calib)}
  if(replay&&!fromReplay)return;       // 回放錄音中：畫面交給錄下來的快照
  if(playing&&!fromReplay)return;      // 回放譜中：畫面交給回放
  showDiag(d.diag);
  drawScore(d.score);
  if(d.score&&d.score.running&&!mOn&&!ac){$("mstat").textContent=`節拍器（示範）：${d.score.bpm} BPM、最小 ${d.score.sub} 分音符`}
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
// ---- 麥克風選擇 ----
// 兩組來源：①程式所在機器（UNO Q）上的錄音裝置 ②打開這個網頁的電腦的麥克風（瀏覽器收音，經 WebSocket 送進去，
// 像通訊軟體選麥克風一樣；瀏覽器只在 https 或本機網址下才肯用麥克風）
const LOCALHOST=["localhost","127.0.0.1","::1","[::1]"].includes(location.hostname);
const CAN_WEB=!LOCALHOST&&window.isSecureContext&&!!(navigator.mediaDevices&&window.AudioWorkletNode);
const WORKLET=`class Tap extends AudioWorkletProcessor{constructor(){super();this.b=new Int16Array(2048);this.n=0}
process(inp){const x=inp[0]&&inp[0][0];if(x){for(let i=0;i<x.length;i++){let v=x[i];v=v<-1?-1:(v>1?1:v);this.b[this.n++]=v*32767;
if(this.n===this.b.length){this.port.postMessage(this.b.buffer,[this.b.buffer]);this.b=new Int16Array(2048);this.n=0}}}return true}}
registerProcessor("tap",Tap);`;
let micSig="",micInfo=null,webDevs=[],web=null;
function micMsg(t,bad){const m=$("micmsg");m.textContent=t||"";m.classList.toggle("bad",!!bad)}
async function listWebDevs(){
  if(!CAN_WEB){webDevs=[];return}
  try{webDevs=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==="audioinput"&&d.deviceId!=="communications")
        .map(d=>({id:d.deviceId,name:d.label}))}catch(e){webDevs=[]}
}
function renderMics(force){
  const d=micInfo,sel=$("micsel");if(!d)return;
  const groups=[[d.backend==="alsa"?"UNO Q 上的裝置":"程式所在電腦的裝置",d.opts.filter(o=>o.id!=="web").map(o=>[o.id,o.name])]];
  if(CAN_WEB){
    let w=webDevs.filter(x=>x.name).map(x=>["web:"+x.id,"這台電腦："+x.name]);
    if(!w.length)w=[["web:default","這台電腦的麥克風（第一次會問要不要允許）"]];
    if(d.want==="web"&&!web)w.push(["web",(d.opts.find(o=>o.id==="web")||{name:"另一個瀏覽器"}).name+"（別的網頁在送）"]);
    groups.push(["這台電腦（瀏覽器收音，送進"+(d.backend==="alsa"?"板子":"程式")+"）",w]);
  }else if(!LOCALHOST&&d.https_port){
    groups.push(["這台電腦",[["gohttps","用這台電腦的麥克風…（會切到 https 網址）"]]]);
  }
  const val=web&&d.want==="web"?"web:"+web.id:d.want;
  const sig=JSON.stringify(groups)+val;
  if(!force&&(sig===micSig||document.activeElement===sel))return;
  micSig=sig;sel.innerHTML="";
  for(const [label,opts] of groups){
    const g=document.createElement("optgroup");g.label=label;
    for(const [v,t] of opts){const op=document.createElement("option");op.value=v;op.textContent=t;g.appendChild(op)}
    sel.appendChild(g);
  }
  sel.value=val;if(sel.selectedIndex<0&&web)sel.value="web:default";if(sel.selectedIndex<0)sel.selectedIndex=0;
}
async function loadMics(force){
  try{
    const d=await (await fetch("/mics",{cache:"no-store"})).json();
    if(!d.opts||!d.opts.length){$("microw").style.display="none";return}
    $("microw").style.display="";micInfo=d;
    await listWebDevs();renderMics(force);
    if(web&&d.want==="web"){if(web.ws&&web.ws.readyState===1)micMsg(`● 正在用這台電腦的「${web.name}」收音`)}
    else if(!web||d.want!=="web")micMsg(d.err,!!d.err);
  }catch(e){}
}
function stopWeb(){
  if(!web)return;const w=web;web=null;w.on=false;
  try{w.ws&&w.ws.close()}catch(e){}
  try{w.stream.getTracks().forEach(t=>t.stop())}catch(e){}
  try{w.ctx.close()}catch(e){}
}
function openWs(){
  if(!web||!web.on)return;
  const w=web,ws=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/audio");
  ws.binaryType="arraybuffer";w.ws=ws;
  ws.onopen=()=>{ws.send(JSON.stringify({sr:w.ctx.sampleRate,name:w.name}));micMsg(`● 正在用這台電腦的「${w.name}」收音`);setTimeout(()=>loadMics(true),400)};
  ws.onclose=()=>{if(web===w&&w.on&&w.ws===ws){micMsg("和"+(micInfo&&micInfo.backend==="alsa"?"板子":"程式")+"的連線中斷，重新連線中…",true);setTimeout(openWs,1000)}};
}
async function startWeb(id){
  stopWeb();micMsg("正在開啟這台電腦的麥克風…");
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:{deviceId:id&&id!=="default"?{exact:id}:undefined,
      echoCancellation:false,noiseSuppression:false,autoGainControl:false,channelCount:1}});
    const ctx=new (window.AudioContext||window.webkitAudioContext)();await ctx.resume();
    await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET],{type:"application/javascript"})));
    const node=new AudioWorkletNode(ctx,"tap"),mute=ctx.createGain();mute.gain.value=0;   // 接到輸出（音量 0）才會一直處理
    ctx.createMediaStreamSource(stream).connect(node);node.connect(mute);mute.connect(ctx.destination);
    const tr=stream.getAudioTracks()[0];
    const w={id:(tr.getSettings&&tr.getSettings().deviceId)||id||"default",name:tr.label||"麥克風",stream,ctx,ws:null,on:true};
    web=w;
    node.port.onmessage=e=>{const ws=w.ws;if(ws&&ws.readyState===1&&ws.bufferedAmount<262144)ws.send(e.data)};
    tr.onended=()=>{if(web===w){stopWeb();micMsg("這台電腦的麥克風被拔掉或停用了",true);loadMics(true)}};
    try{localStorage.setItem("webMic",w.id)}catch(e){}
    openWs();
  }catch(e){
    stopWeb();
    micMsg(e&&e.name==="NotAllowedError"?"瀏覽器不允許用麥克風：點網址列左邊的圖示，把「麥克風」改成允許":
           "打不開這台電腦的麥克風："+(e&&e.message||e),true);
    loadMics(true);
  }
}
$("micsel").onchange=async()=>{
  const sel=$("micsel"),v=sel.value;sel.blur();
  if(v==="gohttps"){location.href=`https://${location.hostname}:${micInfo.https_port}/`;return}
  if(v==="web")return;
  if(v.startsWith("web:")){await startWeb(v.slice(4));return}
  stopWeb();try{localStorage.removeItem("webMic")}catch(e){}
  micMsg("切換中…");
  try{
    const r=await (await fetch("/pin",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({mic:v})})).json();
    micMsg(r.msg,!r.ok);
  }catch(e){micMsg("切換失敗，請再試一次",true)}
  setTimeout(()=>loadMics(true),1500);
};
$("micref").onclick=()=>loadMics(true);
if(CAN_WEB){
  navigator.mediaDevices.addEventListener("devicechange",()=>loadMics(true));
  let saved=null;try{saved=localStorage.getItem("webMic")}catch(e){}
  if(saved){   // 上次用這台電腦的麥克風：瀏覽器規定要點一下頁面才能開始收音
    setTimeout(()=>{if(!web)micMsg("點一下頁面任何地方，就會接回這台電腦的麥克風")},800);
    const go=()=>{document.removeEventListener("pointerdown",go,true);if(!web)startWeb(saved)};
    document.addEventListener("pointerdown",go,true);
  }
}
loadMics(true);setInterval(()=>loadMics(false),4000);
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
            recv = time.monotonic()
            if data.get("rec") == "svg":                 # 網頁把畫好的樂譜圖送來存（直接寫檔，不經過聽音執行緒）
                ok = REC.save_svg(str(data.get("id", "")), str(data.get("svg", "")))
                body = json.dumps({"msg": "樂譜圖已儲存" if ok else "樂譜圖沒有儲存"}, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if "mic" in data:                            # 網頁上換麥克風（直接切換，不經過聽音執行緒）
                ok, msg = MIC.select(str(data["mic"])) if MIC else (False, "現在不是用麥克風收音（示範／WAV 模式）")
                body = json.dumps({"ok": ok, "msg": msg}, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if data.get("metro") or data.get("rec"):
                cmd = dict(data, event=threading.Event(), reply=None, recv=recv)
            elif data.get("clear"):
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

    def ws_audio(self):
        """最小的 WebSocket 伺服器（只收不送）：第一則文字訊息是 {"sr": 取樣率, "name": 裝置名稱}，
        之後每則二進位訊息是 16-bit 單聲道 PCM"""
        import base64
        import hashlib
        import struct
        key = self.headers.get("Sec-WebSocket-Key")
        if not key or self.headers.get("Upgrade", "").lower() != "websocket" or MIC is None:
            self.send_error(400)
            return
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        rf, token = self.rfile, None

        def read(n):
            b = rf.read(n)
            if len(b) < n:
                raise EOFError
            return b
        try:
            while True:
                h = read(2)
                op, masked, ln = h[0] & 0x0F, h[1] & 0x80, h[1] & 0x7F
                if ln == 126:
                    ln = struct.unpack(">H", read(2))[0]
                elif ln == 127:
                    ln = struct.unpack(">Q", read(8))[0]
                if ln > 1 << 20:                        # 一則訊息不會超過 1 MB
                    break
                mask = read(4) if masked else None
                data = read(ln) if ln else b""
                if mask:
                    a = np.frombuffer(data, np.uint8)
                    data = (a ^ np.resize(np.frombuffer(mask, np.uint8), len(a))).tobytes()
                if op == 8:                             # 關閉
                    break
                if op == 9:                             # ping → pong
                    self.wfile.write(bytes([0x8A, len(data)]) + data[:125])
                    self.wfile.flush()
                elif op == 1:
                    msg = json.loads(data.decode("utf-8") or "{}")
                    if token is None:
                        token = MIC.web_open(int(msg.get("sr", T.SR)), str(msg.get("name", "")))
                elif op in (0, 2) and token is not None:
                    MIC.web_push(token, data[: len(data) // 2 * 2])
        except (EOFError, OSError, ValueError):
            pass
        finally:
            if token is not None:
                MIC.web_close(token)
            try:
                self.wfile.write(b"\x88\x00")
                self.wfile.flush()
            except OSError:
                pass

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/audio":                      # 瀏覽器用 WebSocket 送麥克風的聲音進來
            self.ws_audio()
        elif self.path == "/mics":                       # 麥克風清單（網頁的下拉選單）
            info = MIC.info() if MIC else {"opts": []}
            info["https_port"] = HTTPS_PORT
            body = json.dumps(info, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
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
        elif self.path == "/recordings":                # 錄音清單
            body = json.dumps(REC.list(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/recordings/"):      # 錄音檔案：/recordings/<id>/<檔名>
            parts = self.path.split("?")[0].split("/")
            p = REC.path(parts[2], parts[3]) if len(parts) == 4 else None
            if p is None:
                self.send_error(404)
                return
            ctype = {"wav": "audio/wav", "json": "application/json; charset=utf-8",
                     "abc": "text/plain; charset=utf-8", "svg": "image/svg+xml"}[p.rsplit(".", 1)[1]]
            with open(p, "rb") as fh:
                body = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/abcjs.js":                  # 內建的 abcjs（五線譜），不用網路
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "abcjs-basic-min.js")
            try:
                with open(path, "rb") as fh:
                    body = fh.read()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_error(404)


def ensure_cert(folder: str):
    """https 用的自簽憑證（第一次啟動時產生，存在 .cert/；瀏覽器會警告「不是私人連線」，按「繼續前往」即可）"""
    import shutil
    import subprocess
    cert, key = os.path.join(folder, "cert.pem"), os.path.join(folder, "key.pem")
    if os.path.exists(cert) and os.path.exists(key):
        return cert, key
    os.makedirs(folder, exist_ok=True)
    if shutil.which("openssl"):
        r = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256",
                            "-days", "3650", "-subj", "/CN=guitar-fretboard", "-keyout", key, "-out", cert],
                           capture_output=True)
        if r.returncode == 0:
            return cert, key
    try:                                                    # 沒有 openssl 指令：試 cryptography 套件
        import datetime
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, "guitar-fretboard")])
        now = datetime.datetime.now(datetime.timezone.utc)
        c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
             .serial_number(x509.random_serial_number()).not_valid_before(now)
             .not_valid_after(now + datetime.timedelta(days=3650)).sign(k, hashes.SHA256()))
        with open(key, "wb") as f:
            f.write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
        with open(cert, "wb") as f:
            f.write(c.public_bytes(serialization.Encoding.PEM))
        return cert, key
    except Exception:
        return None


class QuietServer(ThreadingHTTPServer):
    """https 連線在握手時被瀏覽器拒絕（還沒按「繼續前往」）是正常的，不要印一大串錯誤"""
    daemon_threads = True

    def handle_error(self, request, client_address):
        import ssl
        import sys
        if isinstance(sys.exc_info()[1], (ssl.SSLError, ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def start_https(host: str, port: int):
    """另外開一個 https 伺服器（同一套網頁）：瀏覽器只在 https 下才肯用麥克風"""
    import ssl
    global HTTPS_PORT
    pair = ensure_cert(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cert"))
    if not pair:
        print("[沒有 openssl，無法開 https：網頁上不能用這台電腦的麥克風]", flush=True)
        return
    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(*pair)
        srv = QuietServer((host, port), Handler)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True, do_handshake_on_connect=False)
    except (OSError, ssl.SSLError) as e:
        print(f"[https 啟動失敗：{e}]", flush=True)
        return
    HTTPS_PORT = port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"https：https://<這台機器的 IP>:{port}/（要用這台電腦的麥克風時開這個；第一次會警告憑證，按「繼續前往」）",
          flush=True)


def main():
    global OUTLIER_SEMITONES, OUTLIER_SEC, KNOCK_FILTER, DEBUG, ANCHOR_SEC, LEVEL_DROP_DB, RELEASE_MODE
    ap = argparse.ArgumentParser(description="吉他指板即時顯示")
    ap.add_argument("--device", type=int, default=None, help="麥克風裝置編號")
    ap.add_argument("--demo", action="store_true", help="播放內建示範旋律，不用麥克風")
    ap.add_argument("--demo-rhythm", action="store_true", help="節奏示範：跟著 90 BPM 節拍器彈小星星，畫成五線譜")
    ap.add_argument("--wav", help="播放 WAV 檔")
    ap.add_argument("--alsa", nargs="?", const="auto", metavar="DEVICE",
                    help="用 arecord 收音（UNO Q 用）；不給裝置就自動找 USB 麥克風，例：--alsa plughw:1,0")
    ap.add_argument("--stdin", action="store_true",
                    help=f"從標準輸入讀 16-bit 單聲道 {T.SR} Hz 的聲音（例：arecord … | python3 fretboard.py --stdin）")
    ap.add_argument("--host", default="127.0.0.1", help="UNO Q 上用 0.0.0.0 讓手機連線")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--https-port", type=int, default=None,
                    help="另外開 https（讓別台電腦的瀏覽器能把麥克風的聲音送進來）；"
                         "--host 不是本機時預設 8443，0 = 不開")
    ap.add_argument("--gate", type=float, default=T.RMS_GATE, help="音量門檻")
    ap.add_argument("--outlier", type=int, default=OUTLIER_SEMITONES,
                    help=f"抗干擾：高出幾個半音算離群，0 = 關閉（預設 {OUTLIER_SEMITONES}）")
    ap.add_argument("--outlier-ms", type=int, default=int(OUTLIER_SEC * 1000),
                    help=f"抗干擾：離群高音要持續幾毫秒才接受（預設 {int(OUTLIER_SEC * 1000)}）")
    ap.add_argument("--anchor-sec", type=float, default=ANCHOR_SEC,
                    help=f"滑鼠鎖定食指位置的時效：幾秒沒在那個把位彈才自動解除（預設 {int(ANCHOR_SEC)}）")
    ap.add_argument("--no-knock-filter", action="store_true", help="關閉敲擊過濾")
    ap.add_argument("--release", choices=["easy", "normal", "hard"], default=RELEASE_MODE,
                    help="斷音：easy 容易斷（預設）／normal 一般／hard 不容易斷")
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
    RELEASE_MODE = a.release

    if a.demo_rhythm:
        source = demo_rhythm_blocks()
    elif a.demo:
        source = realtime(demo_signal(), loop=True)
    elif a.wav:
        source = realtime(T.read_wav(a.wav), loop=True)
    elif a.stdin:
        source = stdin_blocks()
    else:
        global MIC
        state = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mic_choice.json")
        backend = "alsa" if a.alsa else "sd"
        if backend == "sd":
            try:
                import sounddevice  # noqa: F401
            except (ImportError, OSError):      # 沒裝 sounddevice／PortAudio（例如 UNO Q）→ 改用 arecord
                import shutil
                if not shutil.which("arecord"):
                    raise SystemExit("沒有 sounddevice 也沒有 arecord：請 pip install sounddevice，或在 Linux 上裝 alsa-utils")
                backend = "alsa"
        if backend == "alsa":
            initial = None if a.alsa in (None, "auto") else a.alsa       # 指令列指定的優先；沒指定就用上次網頁選的
            MIC = MicSource("alsa", lambda d, stop, status: alsa_blocks(d, stop, status), state, initial,
                            sr=T.SR, hop=T.HOP)
        else:
            initial = None if a.device is None else str(a.device)
            MIC = MicSource("sd", lambda d, stop, status: mic_blocks(None if d is None else int(d), stop),
                            state, initial, sr=T.SR, hop=T.HOP)
        source = MIC.blocks()
    if a.record:
        source = recording(source, a.record)
    threading.Thread(target=feed, args=(source,), daemon=True).start()

    server = ThreadingHTTPServer((a.host, a.port), Handler)
    server.daemon_threads = True
    https_port = a.https_port if a.https_port is not None else (0 if a.host in ("127.0.0.1", "localhost") else 8443)
    if https_port and MIC is not None:
        start_https(a.host, https_port)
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
