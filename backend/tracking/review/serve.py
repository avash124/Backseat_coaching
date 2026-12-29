"""The local web server behind the review pages (frames.py and tracks.py).

It listens on 127.0.0.1 only, and nothing on a page is loaded from anywhere else. A website
that is open in the same browser can still send requests to 127.0.0.1, so three checks keep
it from reading film or changing labels:

- the ``Host`` header must be ours, which stops a foreign domain that resolves to 127.0.0.1;
- answers are marked same-origin, so another site can neither read nor show them;
- a POST needs a header of our own, which a browser doesn't send across sites without asking.

``GET /`` is the app's page, ``GET /<name>`` another file of tracking/review/ (html, css, js),
and ``/api/<path>`` goes to the app. Calls to the app never overlap.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO
from urllib.parse import parse_qsl, urlsplit

if os.name == "nt":
    import msvcrt
else:
    import fcntl

PAGES_DIR = Path(__file__).resolve().parent
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}
POST_HEADER = "X-Review"
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",  # film stays out of the browser's cache folder
}
RETRY_DELAYS_S = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


class BadRequest(ValueError):
    """The request can't be done. The page shows the message, the status is 400."""


class FolderInUse(ValueError):
    """Another process has this review folder open."""


class App:
    """One review page. ``path`` comes without the leading ``/api/``."""

    page: str  # the HTML file in tracking/review/

    def get(self, path: str, query: dict[str, str]) -> tuple[bytes, str] | dict:
        raise BadRequest(f"Unknown request {path!r}")

    def post(self, path: str, body: dict) -> dict:
        raise BadRequest(f"Unknown request {path!r}")


def retry(action: Callable[[], None]) -> None:
    """Run a file operation again if it fails: OneDrive locks files for a moment."""
    for delay in RETRY_DELAYS_S:
        try:
            return action()
        except OSError:
            time.sleep(delay)
    return action()


def save_json(path: Path, data) -> None:
    """Write a file so that it always holds either the old or the new content, never a part."""
    path = Path(path)
    text = json.dumps(data, allow_nan=False, indent=1) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)

    def write():
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    retry(write)


def lock_folder(folder: Path) -> IO:
    """Keep a review folder for this process: two servers would overwrite each other's work.

    The lock holds while the returned file is open. The operating system ends it with the
    process, also after a crash, so the file ``lock`` that stays behind means nothing.
    """
    folder.mkdir(parents=True, exist_ok=True)
    handle = (folder / "lock").open("ab")
    try:
        if os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise FolderInUse(
            f"{folder} is already open in another review page. Go on there, or stop it with "
            "Ctrl+C and start again"
        ) from None
    return handle


class _Handler(BaseHTTPRequestHandler):
    # Keeps connections open. When each was closed after its answer, Windows lost the end of
    # large ones, and pictures never finished loading.
    protocol_version = "HTTP/1.1"
    server: Server

    def do_GET(self):
        url = urlsplit(self.path)
        if not self._host_is_ours():
            return
        if url.path.startswith("/api/"):
            query = dict(parse_qsl(url.query, keep_blank_values=True))
            self._answer(lambda app: app.get(url.path.removeprefix("/api/"), query))
            return
        name = url.path.removeprefix("/") or self.server.app.page
        # Looked up in a listing: a name with a path in it is never one of these files.
        files = {file.name: file for file in PAGES_DIR.iterdir() if file.suffix in CONTENT_TYPES}
        if name in files:
            self._send(200, files[name].read_bytes(), CONTENT_TYPES[files[name].suffix])
        else:
            self._send_json(404, {"error": "No such page"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self._host_is_ours():
            return
        if self.headers.get(POST_HEADER) is None:
            self._send_json(403, {"error": f"The {POST_HEADER} header is missing"})
            return
        path = urlsplit(self.path).path

        def call(app: App) -> dict:
            try:
                data = json.loads(body)
            except ValueError:
                raise BadRequest("The body is not JSON") from None
            if not path.startswith("/api/") or not isinstance(data, dict):
                raise BadRequest("Expected a JSON object sent to /api/")
            return app.post(path.removeprefix("/api/"), data)

        self._answer(call)

    def _host_is_ours(self) -> bool:
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._send_json(403, {"error": "Wrong Host header"})
        return False

    def _answer(self, call: Callable[[App], tuple[bytes, str] | dict]):
        try:
            with self.server.lock:
                result = call(self.server.app)
        except BadRequest as error:
            self._send_json(400, {"error": str(error)})
        except PermissionError as error:
            traceback.print_exc()
            name = Path(error.filename2 or error.filename or "a file").name
            self._send_json(500, {"error": f"Another program has {name} open"})
        except Exception as error:  # noqa: BLE001 - the page must learn that it wasn't done
            traceback.print_exc()
            self._send_json(500, {"error": f"{type(error).__name__}: {error}"})
        else:
            if isinstance(result, dict):
                self._send_json(200, result)
            else:
                self._send(200, *result)

    def _send_json(self, status: int, data: dict):
        self._send(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        """Not every request: the terminal is for the address and for errors."""


class Server(ThreadingHTTPServer):
    # On Windows, address reuse would let a second server take over a port that is in use.
    allow_reuse_address = os.name != "nt"

    def __init__(self, app: App, port: int):
        super().__init__(("127.0.0.1", port), _Handler)
        self.app = app
        self.lock = threading.Lock()


def serve(app: App, port: int, open_browser: bool) -> None:
    try:
        server = Server(app, port)
    except OSError as error:
        raise SystemExit(
            f"Port {port} is in use. Is this page already running in another terminal? "
            f"If not, choose another port with --port. ({error})"
        ) from None
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Review page: {url}\nEvery change is saved at once. Stop with Ctrl+C.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()
