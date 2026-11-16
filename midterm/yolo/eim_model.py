"""Edge Impulse .eim 模型的極簡 Python 介面（只用標準函式庫 + numpy/OpenCV）。

.eim 是 Edge Impulse 匯出給 Linux 的模型執行檔，Arduino App Lab 內建的人臉偵測、
YOLOX-Nano 都是這個格式。執行它時給一個 Unix socket 路徑，它就在那裡等 JSON 指令：

    {"hello": 1, "id": 1}            → 回傳模型資訊（輸入大小、標籤、類型）
    {"classify": [...], "id": 2}     → 回傳推論結果（bounding_boxes）

所以「換權重」只要換 .eim 檔，程式會從 hello 自動讀到輸入尺寸和標籤。
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Box:
    label: str
    score: float
    x: int
    y: int
    w: int
    h: int


class EimModel:
    def __init__(self, path: str):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        os.chmod(path, 0o755)
        self.path = path
        self._dir = tempfile.mkdtemp(prefix="eim-")
        self._sock_path = os.path.join(self._dir, "runner.sock")
        self._proc = subprocess.Popen([path, self._sock_path],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            if os.path.exists(self._sock_path):
                break
            time.sleep(0.1)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(self._sock_path)
        self._id = 0

        info = self._send({"hello": 1})
        if not info.get("success"):
            raise RuntimeError(f"模型初始化失敗：{info}")
        p = info["model_parameters"]
        self.project = info.get("project", {}).get("name", os.path.basename(path))
        self.width = int(p["image_input_width"])
        self.height = int(p["image_input_height"])
        self.channels = int(p["image_channel_count"])
        self.labels = list(p["labels"])
        self.model_type = p.get("model_type", "")
        self.resize_mode = p.get("image_resize_mode", "squash")
        # 模型若提供共享記憶體，就直接把像素寫進去，比把幾十萬個數字轉成 JSON 快很多
        self._shm = None
        shm = info.get("features_shm")
        if shm and shm.get("type") == "float32":
            try:
                self._shm = np.memmap("/dev/shm/" + shm["name"].lstrip("/"), dtype=np.float32,
                                      mode="r+", shape=(int(shm["elements"]),))
            except OSError:
                self._shm = None
        if self.model_type not in ("object_detection", "constrained_object_detection"):
            raise RuntimeError(f"這支程式只支援物件偵測模型，{path} 是 {self.model_type}")

    def _send(self, msg: dict) -> dict:
        self._id += 1
        msg["id"] = self._id
        self._sock.sendall(json.dumps(msg).encode())
        buf = b""
        while True:
            chunk = self._sock.recv(1 << 20)
            if not chunk:
                raise RuntimeError("模型程序關閉了連線")
            buf += chunk
            # 回應沒有分隔符號，能完整解析成 JSON 就代表收完了
            try:
                return json.loads(buf.rstrip(b"\x00").decode())
            except json.JSONDecodeError:
                continue

    def _prepare(self, frame: np.ndarray):
        """依模型的 resize 模式把畫面縮到輸入大小，回傳 (輸入影像, 座標換算函式)。"""
        fh, fw = frame.shape[:2]
        W, H = self.width, self.height
        if self.resize_mode == "fit-shortest":       # 置中裁切
            s = max(W / fw, H / fh)
            nw, nh = round(fw * s), round(fh * s)
            img = cv2.resize(frame, (nw, nh))
            ox, oy = (nw - W) // 2, (nh - H) // 2
            img = img[oy:oy + H, ox:ox + W]
            to_frame = lambda x, y: ((x + ox) / s, (y + oy) / s)
        elif self.resize_mode == "fit-longest":      # 補黑邊
            s = min(W / fw, H / fh)
            nw, nh = round(fw * s), round(fh * s)
            img = np.zeros((H, W, 3), np.uint8)
            ox, oy = (W - nw) // 2, (H - nh) // 2
            img[oy:oy + nh, ox:ox + nw] = cv2.resize(frame, (nw, nh))
            to_frame = lambda x, y: ((x - ox) / s, (y - oy) / s)
        else:                                        # squash：直接拉伸
            img = cv2.resize(frame, (W, H))
            to_frame = lambda x, y: (x * fw / W, y * fh / H)
        return img, to_frame

    def detect(self, frame_bgr: np.ndarray, min_score: float = 0.0) -> tuple[list[Box], float]:
        """回傳 (偵測框清單（原畫面座標）, 推論毫秒)。"""
        img, to_frame = self._prepare(frame_bgr)
        if self.channels == 1:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.uint32)
            packed = (g << 16) | (g << 8) | g
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.uint32)
            packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        flat = packed.ravel()
        if self._shm is not None and flat.size <= self._shm.size:
            self._shm[:flat.size] = flat
            res = self._send({"classify_shm": {"elements": int(flat.size)}})
        else:
            res = self._send({"classify": flat.tolist()})
        if not res.get("success"):
            raise RuntimeError(f"推論失敗：{res.get('error', res)}")
        result = res.get("result", {})
        ms = float(res.get("timing", {}).get("classification", 0)) + float(res.get("timing", {}).get("dsp", 0))
        boxes = []
        for b in result.get("bounding_boxes", []):
            if b["value"] < min_score:
                continue
            x1, y1 = to_frame(b["x"], b["y"])
            x2, y2 = to_frame(b["x"] + b["width"], b["y"] + b["height"])
            boxes.append(Box(b["label"], float(b["value"]), int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
        return boxes, ms

    def close(self):
        try:
            self._sock.close()
        finally:
            self._proc.terminate()
