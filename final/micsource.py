"""麥克風選擇：列出這台機器上的麥克風，網頁上選了就立刻切換（不用重開程式）。

- 電腦（sounddevice）：列出系統裡的錄音裝置（Windows 只列同一組驅動，避免同一支麥克風出現好幾次）
- UNO Q（arecord）：列出 USB 麥克風和 UNO Q Audio（電腦經 USB 線送來的聲音），略過沒有麥克風的板載 Imola
- 選擇存在 mic_choice.json（用裝置名稱記，不用編號；重開機編號變了也找得到）；
  找不到記住的那支（例如現場沒插）就自動選
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time

AUTO = "auto"


def alsa_list() -> list[dict]:
    """arecord -l → [{id: plughw:卡,裝置, name: 顯示名稱, key: 卡名,裝置}]"""
    try:
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = re.findall(r"^card (\d+): (\S+) \[(.*?)\], device (\d+): .*?\[(.*?)\]", out, re.M)
    per_card = {}
    for r in rows:
        per_card[r[0]] = per_card.get(r[0], 0) + 1
    opts = []
    for card, cid, cname, dev, dname in rows:
        low = (cid + " " + cname).lower()
        if "imola" in low:                                  # UNO Q 板載音效晶片：沒有麥克風
            continue
        if "gadget" in low or "uac2" in low:
            name = "UNO Q Audio（電腦經 USB 線送來的聲音）"
        else:
            name = cname or cid
            if per_card[card] > 1:
                name += f"：{dname}"
        opts.append({"id": f"plughw:{card},{dev}", "name": name, "key": f"{cid},{dev}",
                     "gadget": "gadget" in low or "uac2" in low})
    return opts


def alsa_auto(opts: list[dict]) -> str | None:
    """自動：優先 USB 麥克風，其次 UNO Q Audio"""
    usb = [o for o in opts if not o["gadget"]]
    pick = (usb or opts or [None])[0]
    return pick["id"] if pick else None


_SKIP = ("sound mapper", "音效對應表", "primary sound capture", "主要音效擷取")


def sd_list() -> list[dict]:
    """sounddevice 的錄音裝置 → [{id: 編號, name, key: 名稱}]"""
    import sounddevice as sd
    devs = sd.query_devices()
    try:
        d_in = sd.default.device[0]
        api = devs[d_in]["hostapi"] if d_in is not None and d_in >= 0 else None
    except Exception:
        api = None
    if api is None:                                         # 沒有預設麥克風：用第一個有錄音裝置的驅動
        api = next((d["hostapi"] for d in devs if d["max_input_channels"] > 0), 0)
    opts, seen = [], set()
    for i, d in enumerate(devs):
        n = d["name"]
        if d["max_input_channels"] <= 0 or d["hostapi"] != api or any(s in n.lower() for s in _SKIP):
            continue
        key = n if n not in seen else f"{n} #{i}"
        seen.add(n)
        opts.append({"id": str(i), "name": n, "key": key})
    return opts


def sd_default_name() -> str:
    try:
        import sounddevice as sd
        return sd.query_devices(kind="input")["name"]
    except Exception:
        return ""


class MicSource:
    """可以隨時換麥克風的聲音來源。

    opener(device, stop, status) 回傳聲音區塊的產生器：device 是 None（自動）或選項的 id；
    stop() 變成 True 時要盡快結束；status(msg) 用來回報「收不到聲音」之類的狀態"""

    def __init__(self, backend: str, opener, state_path: str, initial: str | None = None):
        self.backend = backend                  # "sd"（電腦）或 "alsa"（UNO Q／Linux）
        self.opener = opener
        self.path = state_path
        self.err = ""
        self.active = None                      # 真的收到聲音的那支
        self._hold = 0.0                        # 「已換回原本的麥克風」這類訊息至少顯示到這個時間
        self.want = initial if initial is not None else self._load()

    # ---- 清單 ----
    def _raw(self) -> list[dict]:
        try:
            return alsa_list() if self.backend == "alsa" else sd_list()
        except Exception:
            return []

    def options(self) -> list[dict]:
        raw = self._raw()
        if self.backend == "alsa":
            auto = alsa_auto(raw)
            name = next((o["name"] for o in raw if o["id"] == auto), "找不到錄音裝置")
            first = {"id": AUTO, "name": f"自動（優先 USB 麥克風）：{name}"}
        else:
            dn = sd_default_name()
            first = {"id": AUTO, "name": f"系統預設：{dn}" if dn else "系統預設"}
        opts = [first] + [{"id": o["id"], "name": o["name"]} for o in raw]
        if self.want not in {o["id"] for o in opts}:            # 指令列指定、清單裡沒有的裝置
            opts.append({"id": self.want, "name": self.want})
        return opts

    def info(self) -> dict:
        return {"want": self.want, "active": self.active, "err": self.err, "opts": self.options()}

    # ---- 記住選擇 ----
    def _load(self) -> str:
        try:
            with open(self.path, encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, ValueError):
            return AUTO
        if saved.get("backend") != self.backend or not saved.get("key"):
            return AUTO
        hit = next((o for o in self._raw() if o["key"] == saved["key"]), None)
        if hit:
            print(f"麥克風：沿用上次選的「{hit['name']}」", flush=True)
            return hit["id"]
        print(f"麥克風：上次選的「{saved.get('name', '')}」現在沒接，改用自動", flush=True)
        return AUTO

    def _save(self, opt: dict | None):
        try:
            if opt is None:
                if os.path.exists(self.path):
                    os.remove(self.path)
                return
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"backend": self.backend, "key": opt["key"], "name": opt["name"]}, f, ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"[沒辦法記住麥克風選擇：{e}]", flush=True)

    def select(self, mid: str) -> tuple[bool, str]:
        if mid == AUTO:
            self.want, self.err, self._hold = AUTO, "", 0.0
            self._save(None)
            return True, "麥克風：改成自動選擇"
        opt = next((o for o in self._raw() if o["id"] == mid), None)
        if opt is None:
            return False, "清單裡沒有這支麥克風（可能拔掉了），請按 ↻ 重新整理"
        self.want, self.err, self._hold = mid, "", 0.0
        self._save(opt)
        return True, f"麥克風：切換到「{opt['name']}」"

    # ---- 聲音 ----
    def _status(self, msg: str):
        if msg or time.monotonic() > self._hold:
            self.err = msg

    def blocks(self):
        last_good, fails = None, 0
        while True:
            dev = self.want
            stop = (lambda d=dev: self.want != d)
            got = False
            gen = None
            try:
                gen = self.opener(None if dev == AUTO else dev, stop, self._status)
                for b in gen:
                    if not got:
                        got, last_good, fails = True, dev, 0
                        self.active = dev
                        if time.monotonic() > self._hold:
                            self.err = ""
                    yield b
                    if stop():
                        break
            except Exception as e:                              # 打不開（被占用、拔掉、不支援 44.1 kHz…）
                fails += 1
                self.active = None
                self.err = f"這支麥克風打不開：{e}"
                print(f"[麥克風打不開：{e}]", flush=True)
                if self.want == dev and not got:
                    if last_good is not None and last_good != dev:
                        self.want = last_good                   # 換回剛才能用的那支
                        self.err += "（已換回原本的麥克風）"
                        self._hold = time.monotonic() + 10
                        self._save(next((o for o in self._raw() if o["id"] == last_good), None))
                    elif dev != AUTO and fails >= 3:
                        self.want = AUTO
                        self.err += "（改用自動）"
                        self._hold = time.monotonic() + 10
                        self._save(None)
                time.sleep(1.0)
            finally:
                if gen is not None:
                    gen.close()
            if not stop():
                time.sleep(0.3)                                 # 產生器自己結束了：稍等再開
