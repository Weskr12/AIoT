"""在 UNO Q 上即時辨識手機串流，並用網頁顯示標註後的畫面。

    python3 detect_stream.py --model models/lw-face-det.eim
    python3 detect_stream.py --model models/yolo-x-nano.eim --source rtsp://127.0.0.1:8554/phone

換權重 = 換 --model 指向的 .eim 檔，輸入大小和標籤會自動從模型讀出來。

網頁：
    http://<板子IP>:8090/               觀看標註畫面
    http://<板子IP>:8090/stream.mjpg    MJPEG 串流（可給其他程式用）
    http://<板子IP>:8090/detections     最新一張的偵測結果（JSON）
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from eim_model import EimModel  # noqa: E402

COLORS = [(0, 200, 255), (60, 220, 60), (255, 140, 0), (200, 80, 255), (0, 120, 255), (255, 60, 120)]


class LatestFrame:
    """背景執行緒一直讀串流，只保留最新一張，推論慢的時候自動丟掉舊畫面，延遲不會累積。"""

    def __init__(self, source: str):
        self.source = source
        self.frame = None
        self.count = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            cap = cv2.VideoCapture(int(self.source) if self.source.isdigit() else self.source)
            if not cap.isOpened():
                print(f"等待串流 {self.source} ...（如果手機已在推流卻連不上，"
                      "請確認推流頁的 video codec 選的是 H264，這裡解不開 AV1）", flush=True)
                time.sleep(2)
                continue
            print(f"已連上 {self.source}", flush=True)
            while True:
                ok, f = cap.read()
                if not ok:
                    print("串流中斷，重新連線", flush=True)
                    break
                with self.lock:
                    self.frame = f
                    self.count += 1
            cap.release()
            time.sleep(1)

    def get(self):
        with self.lock:
            return self.frame, self.count


class State:
    jpeg: bytes | None = None
    detections: dict = {}
    cond = threading.Condition()


PAGE = """<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>UNO Q 即時辨識</title>
<style>body{margin:0;background:#13212C;color:#F4F2EC;font-family:sans-serif;text-align:center}
img{max-width:100%;height:auto}p{margin:8px;font-size:18px}</style></head>
<body><p>UNO Q 即時辨識：<b>%MODEL%</b></p><img src="/stream.mjpg"><p id="d"></p>
<script>setInterval(async()=>{try{const r=await (await fetch('/detections')).json();
document.getElementById('d').textContent=`推論 ${r.infer_ms} ms ・ ${r.fps} fps ・ `+
(r.boxes.map(b=>`${b.label} ${(b.score*100).toFixed(0)}%`).join('、')||'沒有偵測到')}catch(e){}},500)</script>
</body></html>"""


def make_handler(model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                body = PAGE.replace("%MODEL%", model_name).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/detections":
                body = json.dumps(State.detections, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with State.cond:
                            State.cond.wait(timeout=5)
                            jpg = State.jpeg
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

    return Handler


def draw(frame: np.ndarray, boxes, labels, text: str) -> np.ndarray:
    for b in boxes:
        c = COLORS[labels.index(b.label) % len(COLORS)] if b.label in labels else COLORS[0]
        cv2.rectangle(frame, (b.x, b.y), (b.x + b.w, b.y + b.h), c, 3)
        tag = f"{b.label} {b.score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (b.x, max(b.y - th - 10, 0)), (b.x + tw + 8, max(b.y, th + 10)), c, -1)
        cv2.putText(frame, tag, (b.x + 4, max(b.y - 6, th + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
    cv2.putText(frame, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser(description="UNO Q 即時物件偵測（可替換 .eim 權重）")
    ap.add_argument("--model", required=True, help=".eim 模型檔路徑")
    ap.add_argument("--source", default="rtsp://127.0.0.1:8554/phone", help="RTSP 網址或攝影機編號")
    ap.add_argument("--threshold", type=float, default=0.5, help="信心分數門檻")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-width", type=int, default=960, help="輸出畫面寬度上限（省頻寬）")
    ap.add_argument("--frames", type=int, default=0, help="處理幾張後結束並印出統計，0 表示一直跑（測試用）")
    args = ap.parse_args()

    model = EimModel(args.model)
    name = os.path.basename(args.model)
    print(f"模型 {name}（{model.project}）：輸入 {model.width}x{model.height}x{model.channels}，"
          f"{len(model.labels)} 個類別，resize={model.resize_mode}", flush=True)

    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(name))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"網頁：http://<板子IP>:{args.port}/", flush=True)

    src = LatestFrame(args.source)
    last_seen, done, fps, t_last = -1, 0, 0.0, time.time()
    infer_total, t0 = 0.0, None
    try:
        while True:
            frame, n = src.get()
            if frame is None or n == last_seen:
                time.sleep(0.005)
                continue
            last_seen = n
            if frame.shape[1] > args.max_width:
                s = args.max_width / frame.shape[1]
                frame = cv2.resize(frame, (args.max_width, round(frame.shape[0] * s)))

            t = time.time()
            boxes, ms = model.detect(frame, args.threshold)
            infer_ms = (time.time() - t) * 1000
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(now - t_last, 1e-6) if done else 0.0
            t_last = now
            done += 1
            if t0 is None:
                t0 = now
            infer_total += infer_ms

            text = f"{name}  {infer_ms:.0f} ms  {fps:.1f} fps"
            out = draw(frame, boxes, model.labels, text)
            ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 75])
            with State.cond:
                State.jpeg = jpg.tobytes() if ok else State.jpeg
                State.detections = {
                    "model": name, "infer_ms": round(infer_ms), "model_ms": round(ms), "fps": round(fps, 1),
                    "boxes": [{"label": b.label, "score": round(b.score, 3), "x": b.x, "y": b.y, "w": b.w, "h": b.h}
                              for b in boxes],
                }
                State.cond.notify_all()

            if args.frames and done >= args.frames:
                el = now - t0
                print(f"處理 {done} 張，平均每張 {infer_total / done:.0f} ms（含前處理），"
                      f"整體 {(done - 1) / el if el else 0:.1f} fps，最後一張偵測到 {len(boxes)} 個："
                      f"{[(b.label, round(b.score, 2)) for b in boxes]}", flush=True)
                break
    finally:
        model.close()
        server.shutdown()


if __name__ == "__main__":
    main()
