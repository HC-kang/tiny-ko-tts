"""청취 페이지 하나를 다른 기기에서 들을 수 있게 연다. 읽기만 되고, 이 페이지와 그 소리 말고는 내주지 않는다.

    .venv/bin/python scripts/serve_listen.py listen/pilot.html --host <이 기기의 사설망 주소> --port 8790

페이지 안에 든 소리를 메모리에서 떼어 따로 내준다. 첫 화면이 바로 뜨고, 구간 요청(Range)을 받아야 재생하는 iOS Safari에서도 나온다.
"""
import argparse, base64, hashlib, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def unpack(page):
    sounds = {}

    def keep(match):
        data = base64.b64decode(match[1])
        path = f"/sound/{hashlib.sha256(data).hexdigest()[:16]}.mp3"     # 페이지를 다시 만들어도, 열어 둔 옛 페이지에서 엉뚱한 소리가 나지 않는다
        sounds[path] = data
        return f'src="{path}"'
    text = re.sub(r'src="data:audio/mpeg;base64,([^"]+)"', keep, page)
    return text.encode(), sounds


def refresh(server):
    """페이지 파일이 바뀌었으면 다시 읽는다. 앞 페이지의 소리도 남겨 둔다."""
    changed = server.source.stat().st_mtime_ns
    if changed != server.read_at:
        page, sounds = unpack(server.source.read_text(encoding="utf-8"))
        server.page, server.sounds, server.read_at = page, {**server.sounds, **sounds}, changed


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self, body=True):
        path = self.path.split("?")[0]
        if path == "/":
            refresh(self.server)
        data, kind = (self.server.page, "text/html; charset=utf-8") if path == "/" else (self.server.sounds.get(path), "audio/mpeg")
        if data is None:
            self.send_error(404)
            return
        start, end, asked = 0, len(data) - 1, re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if asked and any(asked.groups()):
            a, b = asked.groups()
            start, end = (int(a), min(int(b), end) if b else end) if a else (max(0, len(data) - int(b)), end)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        if body:
            self.wfile.write(data[start:end + 1])

    def do_HEAD(self):
        self.do_GET(body=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("page", type=Path)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0은 쓰지 않는다. 열 네트워크의 주소를 적는다")
    p.add_argument("--port", type=int, default=8790)
    a = p.parse_args()
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    server.source, server.page, server.sounds, server.read_at = a.page, b"", {}, None
    refresh(server)
    print(f"http://{a.host}:{a.port}/ 소리 {len(server.sounds)}개", flush=True)
    server.serve_forever()
