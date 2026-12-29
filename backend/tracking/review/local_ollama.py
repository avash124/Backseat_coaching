"""Short-lived, local-only Ollama worker for reviewing training footage.

The installed Ollama app can keep running. Use a separate loopback server with cloud
features off, no automatic downloads, and a single pinned vision model. Never log a
request, a model reply, or the server's output (any of them could contain film).
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager, suppress

HOST = "127.0.0.1"
MODEL = "qwen3-vl:4b"
DIGEST = "a1b29c246319cdcb1f3842f36d29f198f737c0cf516ba1bcba34b1b974e87980"


class LocalModelError(RuntimeError):
    pass


def _api(port: int, endpoint: str, data: dict | None = None, timeout: int = 90) -> dict:
    # A direct TCP connection ignores proxy settings and never follows redirects.
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        body = json.dumps(data) if data is not None else None
        conn.request(
            "POST" if body else "GET",
            "/api/" + endpoint,
            body,
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        if response.status != 200:
            raise LocalModelError(f"Local Ollama /api/{endpoint} returned HTTP {response.status}")
        result = json.loads(response.read())
        if not isinstance(result, dict) or "error" in result:
            raise LocalModelError(f"Local Ollama /api/{endpoint} failed")
        return result
    finally:
        conn.close()


def _check_model(port: int):
    models = _api(port, "tags").get("models", [])
    if not any(m.get("name") == MODEL and m.get("digest") == DIGEST for m in models):
        raise LocalModelError(
            f"Expected local {MODEL} ({DIGEST[:12]}). Check 'ollama list'. "
            f"If missing, run 'ollama pull {MODEL}' before starting."
        )
    info = _api(port, "show", {"model": MODEL})
    if (
        info.get("remote_host")
        or info.get("remote_model")
        or "vision" not in info.get("capabilities", [])
    ):
        raise LocalModelError("Expected a local vision model")


@contextmanager
def local_model():
    executable = shutil.which("ollama")
    if not executable:
        raise LocalModelError("Install Ollama and download " + MODEL)
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    env = dict(
        os.environ,
        OLLAMA_HOST=f"{HOST}:{port}",
        OLLAMA_NO_CLOUD="1",
        OLLAMA_NUM_PARALLEL="1",
        OLLAMA_DEBUG="0",
    )
    process = subprocess.Popen(
        [executable, "serve"],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    loaded = False
    try:
        deadline = time.monotonic() + 20
        while True:
            if process.poll() is not None or time.monotonic() > deadline:
                raise LocalModelError("Could not start the local-only Ollama server")
            try:
                _api(port, "version", timeout=2)
                break
            except OSError:
                time.sleep(0.1)
        _check_model(port)

        def predict(jpeg: bytes, prompt: str, schema: dict) -> str:
            nonlocal loaded
            if process.poll() is not None:
                raise LocalModelError("Local Ollama stopped")
            # The first call loads both the language model and the image encoder.
            timeout = 90 if loaded else 300
            loaded = True
            # This pinned model's chat renderer can consume the whole output budget
            # before returning a single label. Give the structured decoder the answer
            # slot directly. [img-0] refers to the single in-memory JPEG below.
            rendered = (
                f"<|im_start|>user\n[img-0]\n{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            result = _api(
                port,
                "generate",
                {
                    "model": MODEL,
                    "stream": False,
                    "raw": True,
                    "format": schema,
                    "options": {"temperature": 0, "num_predict": 96, "num_ctx": 2048},
                    "prompt": rendered,
                    "images": [base64.b64encode(jpeg).decode("ascii")],
                },
                timeout=timeout,
            )
            if not result.get("done") or result.get("done_reason") != "stop":
                raise LocalModelError("Incomplete reply from the local vision model")
            return result["response"]

        yield predict
    finally:
        if loaded and process.poll() is None:
            with suppress(Exception):
                _api(port, "generate", {"model": MODEL, "keep_alive": 0, "stream": False}, 10)
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
