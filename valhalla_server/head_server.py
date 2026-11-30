"""Decode-head server process management (llama.cpp llama-server).

One head at a time on HEAD_PORT. Starting a head replaces the previous one.
Used by modelops deploy stage and by POST /v1/decode-heads/<id>/deploy.

Local launcher tuning is env-driven and read on every ``start()``:

* ``VALHALLA_LLAMA_NGL`` (default ``99``; also accepts ``auto`` / ``all``)
  controls static GPU/CPU layer placement.
* ``VALHALLA_LLAMA_SLEEP_IDLE_SECONDS`` (default ``-1`` = disabled) adds
  llama.cpp idle sleep, which unloads model weights + KV cache after inactivity
  and transparently reloads on the next request.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import urllib.request

from valhalla_server.config import HEAD_HOST, HEAD_PORT, LLAMA_BIN

_proc: subprocess.Popen | None = None
_lock = threading.Lock()
_current: str = ""
_ngl: str = "99"
_sleep_idle_seconds: int = -1


def _ngl_setting() -> str:
    raw = os.environ.get("VALHALLA_LLAMA_NGL", "99").strip().lower()
    if raw in {"auto", "all"}:
        return raw
    try:
        value = int(raw)
    except ValueError:
        return "99"
    return str(value) if value >= 0 else "99"


def _sleep_idle_setting() -> int:
    raw = os.environ.get("VALHALLA_LLAMA_SLEEP_IDLE_SECONDS", "-1").strip()
    try:
        value = int(raw)
    except ValueError:
        return -1
    return value if value >= -1 else -1


def _build_args(gguf_path: str, alias: str, ctx: int, ngl: str,
                sleep_idle_seconds: int) -> list[str]:
    args = [
        str(LLAMA_BIN / "llama-server.exe"),
        "-m", gguf_path,
        "-ngl", ngl,
        "-c", str(ctx),
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--host", HEAD_HOST,
        "--port", str(HEAD_PORT),
        "--alias", alias,
    ]
    if sleep_idle_seconds >= 0:
        args += ["--sleep-idle-seconds", str(sleep_idle_seconds)]
    return args


def _health() -> bool:
    try:
        with urllib.request.urlopen(f"http://{HEAD_HOST}:{HEAD_PORT}/health", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def start(gguf_path: str, alias: str = "mistral-24b", ctx: int = 16384,
          wait_s: int = 180) -> bool:
    global _proc, _current, _ngl, _sleep_idle_seconds
    with _lock:
        if _proc is not None and _proc.poll() is None:
            _proc.terminate()
            try:
                _proc.wait(timeout=10)
            except Exception:
                _proc.kill()
            _proc = None
        _ngl = _ngl_setting()
        _sleep_idle_seconds = _sleep_idle_setting()
        _proc = subprocess.Popen(
            _build_args(gguf_path, alias, ctx, _ngl, _sleep_idle_seconds),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _current = gguf_path
        for _ in range(max(1, wait_s // 2)):
            if _health():
                return True
            if _proc.poll() is not None:
                return False
            time.sleep(2)
        return False


def status() -> dict:
    return {"running": bool(_proc is not None and _proc.poll() is None),
            "healthy": _health(), "gguf": _current,
            "ngl": _ngl, "sleep_idle_seconds": _sleep_idle_seconds,
            "url": f"http://{HEAD_HOST}:{HEAD_PORT}/v1/chat/completions"}
