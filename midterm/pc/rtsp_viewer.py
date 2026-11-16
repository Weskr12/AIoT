"""在電腦上接收 UNO Q 轉送的手機相機畫面（RTSP），用 OpenCV 顯示並計算 FPS。

用法：
    pip install -r requirements.txt
    python rtsp_viewer.py                      # 預設 rtsp://192.168.0.7:8554/phone
    python rtsp_viewer.py --host 192.168.0.7 --path phone
    python rtsp_viewer.py --frames 90 --no-window   # 不開視窗，只收 90 張畫面後印出統計（測試用）

視窗內按 s 存截圖到 snapshots/，按 q 或 Esc 離開。
"""
import argparse
import os
import sys
import time

# 走 TCP 比 UDP 穩定，Wi-Fi 掉封包時畫面不會花掉
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="UNO Q 手機串流 RTSP 觀看器")
    ap.add_argument("--host", default="192.168.0.7", help="UNO Q 的 IP")
    ap.add_argument("--port", type=int, default=8554)
    ap.add_argument("--path", default="phone", help="串流路徑，要和手機推流網址一致")
    ap.add_argument("--frames", type=int, default=0, help="收到幾張就結束，0 表示一直收")
    ap.add_argument("--no-window", action="store_true", help="不顯示視窗（測試用）")
    args = ap.parse_args()

    url = f"rtsp://{args.host}:{args.port}/{args.path}"
    print(f"連線到 {url} ...")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("打不開串流。請確認板子上的 MediaMTX 有在跑，而且手機已經按下 publish。")
        return 1

    count = 0
    t0 = time.time()
    last = t0
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("讀取失敗，串流可能中斷了。")
            break
        count += 1
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if count > 1 else 0.0
        last = now

        if not args.no_window:
            h, w = frame.shape[:2]
            cv2.putText(frame, f"{w}x{h}  {fps:4.1f} fps", (12, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("UNO Q phone stream", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                os.makedirs("snapshots", exist_ok=True)
                name = time.strftime("snapshots/%Y%m%d_%H%M%S.jpg")
                cv2.imwrite(name, frame)
                print("已存檔", name)

        if args.frames and count >= args.frames:
            break

    elapsed = time.time() - t0
    if count:
        h, w = frame.shape[:2] if ok else (0, 0)
        print(f"共收到 {count} 張，{elapsed:.1f} 秒，平均 {count / elapsed:.1f} fps，解析度 {w}x{h}")
    cap.release()
    cv2.destroyAllWindows()
    return 0 if count else 1


if __name__ == "__main__":
    sys.exit(main())
