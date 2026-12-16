"""Một client tối giản cho Chrome DevTools protocol, chỉ dùng thư viện chuẩn: mở Chrome không giao diện, điều khiển
trang bằng sự kiện chuột và bàn phím thật, chụp ảnh. tests/ui_browser_check.py dùng module này.
"""
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path



# ------------------------------------------------------------------ a minimal WebSocket and DevTools client
class CDP:
    def __init__(self, ws_url):
        assert ws_url.startswith("ws://"), ws_url
        hostport, _, path = ws_url[5:].partition("/")
        host, _, port = hostport.partition(":")
        self.sock = socket.create_connection((host, int(port)), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                          f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.sock.recv(1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError("WebSocket handshake refused: " + head.decode(errors="replace"))
        self.next_id, self.events = 0, []

    def _read(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("browser closed the connection")
            buf += chunk
        return buf

    def _send_frame(self, opcode, payload):
        mask = os.urandom(4)
        n = len(payload)
        head = bytes([0x80 | opcode]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n))
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def _recv_message(self):
        message, kind = b"", None
        while True:
            b0, b1 = self._read(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            payload = self._read(n)
            if opcode == 0x9:  # ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x8:
                raise ConnectionError("browser closed the connection")
            kind = opcode if opcode in (0x1, 0x2) else kind
            message += payload
            if b0 & 0x80:
                return message

    def call(self, method, timeout=60, **params):
        self.next_id += 1
        mid = self.next_id
        self._send_frame(0x1, json.dumps({"id": mid, "method": method, "params": params}).encode())
        end = time.time() + timeout
        self.sock.settimeout(timeout)
        while time.time() < end:
            msg = json.loads(self._recv_message())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            if "method" in msg:
                self.events.append(msg)
        raise TimeoutError(method)

    def pump(self, seconds):
        """Keep reading browser events for a moment (console messages, exceptions)."""
        end = time.time() + seconds
        while time.time() < end:
            self.sock.settimeout(max(0.05, end - time.time()))
            try:
                msg = json.loads(self._recv_message())
            except (socket.timeout, TimeoutError):
                return
            if "method" in msg:
                self.events.append(msg)


# ------------------------------------------------------------------ driving the page
class Page:
    def __init__(self, cdp, out_dir):
        self.c, self.out, self.shots = cdp, Path(out_dir), 0
        self.out.mkdir(parents=True, exist_ok=True)
        for domain in ("Page", "Runtime", "Log", "DOM"):
            cdp.call(f"{domain}.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", width=1300, height=1500, deviceScaleFactor=1, mobile=False)

    def js(self, expr):
        r = self.c.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("text", "script error") + " " + json.dumps(r["exceptionDetails"].get("exception", {}))[:200])
        return r["result"].get("value")

    def wait(self, expr, timeout=30, every=0.3):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if self.js(expr):
                    return True
            except RuntimeError:
                pass
            self.c.pump(every)
        return False

    def center(self, selector):
        self.js(f"document.querySelector({selector!r}).scrollIntoView({{block:'center'}})")
        rect = self.js(f"(() => {{ const r = document.querySelector({selector!r}).getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }})()")
        return rect

    def click(self, selector):
        x, y, w, h = self.center(selector)
        px, py = x + w / 2, y + h / 2
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.c.call("Input.dispatchMouseEvent", type=kind, x=px, y=py, button="left", clickCount=1)

    def set_slider(self, selector, fraction):
        """Press and release on the slider track at a fraction of its width, like a click or a drag on it."""
        x, y, w, h = self.center(selector)
        px, py = x + 8 + (w - 16) * fraction, y + h / 2  # the thumb is about 16 px wide
        self.c.call("Input.dispatchMouseEvent", type="mouseMoved", x=px, y=py)
        self.c.call("Input.dispatchMouseEvent", type="mousePressed", x=px, y=py, button="left", clickCount=1)
        self.c.call("Input.dispatchMouseEvent", type="mouseReleased", x=px, y=py, button="left", clickCount=1)

    def choose_file(self, selector, path):
        root = self.c.call("DOM.getDocument", depth=0)["root"]["nodeId"]
        node = self.c.call("DOM.querySelector", nodeId=root, selector=selector)["nodeId"]
        self.c.call("DOM.setFileInputFiles", files=[str(path)], nodeId=node)  # what choosing the file in the dialog does

    def shot(self, name):
        self.shots += 1
        data = self.c.call("Page.captureScreenshot", format="png")["data"]
        path = self.out / f"{self.shots:02d}_{name}.png"
        path.write_bytes(base64.b64decode(data))
        return path

    def text(self, selector):
        return self.js(f"(document.querySelector({selector!r}) || {{}}).innerText || ''") or ""


def find_chrome():
    for name in (os.environ.get("CHROME"), "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        if name and shutil.which(name):
            return shutil.which(name)
    sys.exit("no Chrome or Chromium found on this computer (set CHROME=/path/to/chrome)")


def launch(chrome, profile):
    proc = subprocess.Popen(
        [chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-first-run", "--hide-scrollbars", "--remote-debugging-port=0",
         f"--user-data-dir={profile}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    port_file = Path(profile) / "DevToolsActivePort"
    for _ in range(100):
        if port_file.exists() and port_file.read_text().strip():
            break
        time.sleep(0.1)
    else:
        proc.kill()
        sys.exit("the browser did not start")
    port = port_file.read_text().split()[0]
    for _ in range(50):
        try:
            pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=3))
            page = next(p for p in pages if p.get("type") == "page")
            return proc, page["webSocketDebuggerUrl"]
        except Exception:  # noqa: BLE001
            time.sleep(0.2)
    proc.kill()
    sys.exit("could not reach the browser's debugging port")
