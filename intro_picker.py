"""Numbered local video previews with a Terminal fallback."""
import base64
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
import select
import subprocess
import sys
import webbrowser

from apply_review import binary, h264_options
from highlights import parse_order


def caption(index, moment):
    minutes, seconds = divmod(round(moment["peak"]), 60)
    return f'{index:02}  {moment["label"]}  ·  {minutes}:{seconds:02}'


def preview_page(source, moments, work):
    ff = binary("ffmpeg")
    encoder = h264_options({"bit_rate": "850000"})
    command = [ff, "-v", "error", "-nostdin"]
    cards = []
    for i, m in enumerate(moments, 1):
        path = work / f"preview-{i}.mp4"
        size = m["crop_fraction"]
        x, y = m["center"]
        vf = (f"fps=18,crop=iw*{size}:ih*{size}:iw*{x}-ow/2:ih*{y}-oh/2,"
              "scale=540:540:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1")
        subprocess.run(command + ["-ss", str(m["start"]), "-i", str(source),
                       "-t", str(m["end"]-m["start"]), "-map", "0:v:0", "-an", "-vf", vf,
                       *encoder, "-map_metadata", "-1", "-movflags", "+faststart", str(path)],
                       check=True)
        poster = path.with_suffix(".jpg")
        subprocess.run(command + [
            "-ss", str(m["peak"]-m["start"]), "-i", str(path), "-frames:v", "1",
            "-c:v", "mjpeg", str(poster)], check=True)
        movie = base64.b64encode(path.read_bytes()).decode()
        still = base64.b64encode(poster.read_bytes()).decode()
        cards.append(f"""
        <article>
          <video controls muted loop playsinline preload="none" poster="data:image/jpeg;base64,{still}"
                 src="data:video/mp4;base64,{movie}"></video>
          <h2>{escape(caption(i, m))}</h2>
          <button aria-pressed="false" data-id="{i}">+ Add to intro</button>
        </article>""")
    template = Path(__file__).with_name("intro_picker.html").read_text(encoding="utf-8")
    return template.replace("<!-- cards -->", "".join(cards)).encode("utf-8")


def terminal_order(count):
    while True:
        try:
            return parse_order(input("Intro order (e.g. 3,6,4 or Return to skip): "), count)
        except ValueError as exc:
            print(exc)
        except EOFError:
            return []


def review(page, count):
    """Serve one in-memory page on loopback until the browser or Terminal answers."""
    route = "/" + secrets.token_urlsafe(24)

    class Picker(BaseHTTPRequestHandler):
        timeout = 4

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path != route:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(page)

        def do_POST(self):
            if self.path != route:
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if not 0 <= size <= 80:
                    raise ValueError
                order = parse_order(self.rfile.read(size).decode("ascii"), count)
            except ValueError:
                self.send_error(400)
                return
            self.send_response(204)
            self.end_headers()
            self.server.order = order

    with HTTPServer(("127.0.0.1", 0), Picker) as server:
        server.order = None
        url = f"http://127.0.0.1:{server.server_port}{route}"
        print(f"Local previews available until you choose an intro\n{url}", flush=True)
        webbrowser.open(url)
        while server.order is None:
            print("Choose in the browser, or enter numbers here in playback order "
                  "(e.g. 3,6,4 or Return to skip): ", end="", flush=True)
            while server.order is None:
                ready, _, _ = select.select([server, sys.stdin], [], [])
                if sys.stdin in ready:
                    try:
                        return parse_order(sys.stdin.readline(), count)
                    except ValueError as exc:
                        print(exc)
                        break
                server.handle_request()
        print()
        return server.order


def choose_intro(source, moments, work):
    for i, moment in enumerate(moments, 1):
        print(caption(i, moment))
    if sys.stdin.isatty():
        print("Preparing muted previews…", flush=True)
        try:
            return review(preview_page(source, moments, work), len(moments))
        except (OSError, subprocess.CalledProcessError, webbrowser.Error) as exc:
            print(f"Couldn't open the previews ({exc}). Use the source times above.")
    return terminal_order(len(moments))
