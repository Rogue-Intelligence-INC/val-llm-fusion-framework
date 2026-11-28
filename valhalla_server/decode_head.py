"""Replaceable LM decode head for official evidence and completion paths.

ValhallaBase / the engine body stays the body. This module only talks to an
already-running OpenAI-compatible completion server (typically llama.cpp
``llama-server``). Attaching a different model is a config or environment
change. It does not load a second model into ValhallaBase, and a llama.cpp
chat completion is not a native Fate hidden-state forward.

Settings are read at call time so a process can retarget the head without
editing code.

URL resolution, first match wins:

1. ``VALHALLA_DECODE_HEAD_URL``
2. ``http://{host}:{port}/v1/chat/completions`` built from
   ``VALHALLA_DECODE_HEAD_HOST`` / ``VALHALLA_DECODE_HEAD_PORT`` when either
   is set (host also falls back to ``VALHALLA_HEAD_HOST``)
3. The same URL form from ``VALHALLA_COMPLETION_PORT`` (official writer
   legacy). Host falls back as in (2)
4. The same URL form from ``VALHALLA_HEAD_HOST`` / ``VALHALLA_HEAD_PORT``
   (modelops bind defaults) when either is set
5. ``url`` / ``host`` / ``port`` in the optional JSON config file
6. ``VALHALLA_MISTRAL_URL``
7. Default ``http://127.0.0.1:18080/v1/chat/completions``

Model alias resolution, first match wins:

1. ``VALHALLA_DECODE_HEAD_MODEL``
2. ``VALHALLA_COMPLETION_MODEL``
3. ``VALHALLA_MISTRAL_MODEL``
4. ``model`` in the optional JSON config file
5. Default ``mistral-24b``

The optional JSON file is ``VALHALLA_DECODE_HEAD_CONFIG`` if set, otherwise
``data/decode_head.active.json`` when that file exists. Environment
variables always win over the file.

Disable the head by setting ``VALHALLA_DECODE_HEAD`` to one of ``off``,
``0``, ``false``, ``disabled``, ``none``, ``native``, or ``no``. Unset,
empty, ``mistral``, and any other value leave the head enabled.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import Request, urlopen

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18080
DEFAULT_MODEL = "mistral-24b"
DEFAULT_CHAT_PATH = "/v1/chat/completions"
_DISABLED = frozenset({"off", "0", "false", "disabled", "none", "native", "no"})
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CONFIG = _REPO_ROOT / "data" / "decode_head.active.json"


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _config_path() -> Path | None:
    specified = os.environ.get("VALHALLA_DECODE_HEAD_CONFIG", "").strip()
    if specified:
        return Path(specified)
    if _DEFAULT_CONFIG.is_file():
        return _DEFAULT_CONFIG
    return None


def _file_settings() -> dict[str, Any]:
    path = _config_path()
    if path is None:
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, TypeError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def enabled() -> bool:
    flag = os.environ.get("VALHALLA_DECODE_HEAD")
    if flag is None or not str(flag).strip():
        return True
    return str(flag).strip().lower() not in _DISABLED


def _as_port(value: Any) -> int | None:
    try:
        port = int(value)
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def _chat_url(host: str, port: int) -> str:
    return f"http://{host}:{port}{DEFAULT_CHAT_PATH}"


def _pick_host(*candidates: Any) -> str:
    for value in candidates:
        text = str(value).strip() if value is not None else ""
        if text:
            return text
    return DEFAULT_HOST


def _pick_port(*candidates: Any) -> int:
    for value in candidates:
        port = _as_port(value)
        if port is not None:
            return port
    return DEFAULT_PORT


def settings() -> dict[str, Any]:
    """Live attachment settings. Safe to call repeatedly; contains no secrets."""
    file_cfg = _file_settings()
    sources: dict[str, str] = {}

    if _first_env("VALHALLA_DECODE_HEAD_MODEL"):
        model = _first_env("VALHALLA_DECODE_HEAD_MODEL")
        sources["model"] = "VALHALLA_DECODE_HEAD_MODEL"
    elif _first_env("VALHALLA_COMPLETION_MODEL"):
        model = _first_env("VALHALLA_COMPLETION_MODEL")
        sources["model"] = "VALHALLA_COMPLETION_MODEL"
    elif _first_env("VALHALLA_MISTRAL_MODEL"):
        model = _first_env("VALHALLA_MISTRAL_MODEL")
        sources["model"] = "VALHALLA_MISTRAL_MODEL"
    elif str(file_cfg.get("model") or "").strip():
        model = str(file_cfg["model"]).strip()
        sources["model"] = "config_file"
    else:
        model = DEFAULT_MODEL
        sources["model"] = "default"

    env_head_host = _first_env("VALHALLA_DECODE_HEAD_HOST")
    env_head_port = _first_env("VALHALLA_DECODE_HEAD_PORT")
    env_completion_port = _first_env("VALHALLA_COMPLETION_PORT")
    env_ops_host = _first_env("VALHALLA_HEAD_HOST")
    env_ops_port = _first_env("VALHALLA_HEAD_PORT")
    file_url = str(file_cfg.get("url") or "").strip() or None
    file_host = str(file_cfg.get("host") or "").strip() or None
    file_port = file_cfg.get("port")
    mistral_url = _first_env("VALHALLA_MISTRAL_URL")

    if _first_env("VALHALLA_DECODE_HEAD_URL"):
        url = _first_env("VALHALLA_DECODE_HEAD_URL")
        sources["url"] = "VALHALLA_DECODE_HEAD_URL"
    elif env_head_host or env_head_port:
        url = _chat_url(
            _pick_host(env_head_host, env_ops_host, file_host),
            _pick_port(env_head_port, env_completion_port, env_ops_port, file_port),
        )
        sources["url"] = "VALHALLA_DECODE_HEAD_HOST/PORT"
    elif env_completion_port:
        url = _chat_url(
            _pick_host(env_head_host, env_ops_host, file_host),
            _pick_port(env_completion_port),
        )
        sources["url"] = "VALHALLA_COMPLETION_PORT"
    elif env_ops_host or env_ops_port:
        url = _chat_url(
            _pick_host(env_ops_host, file_host),
            _pick_port(env_ops_port, file_port),
        )
        sources["url"] = "VALHALLA_HEAD_HOST/PORT"
    elif file_url:
        url = file_url
        sources["url"] = "config_file"
    elif file_host or file_port is not None:
        url = _chat_url(_pick_host(file_host), _pick_port(file_port))
        sources["url"] = "config_file"
    elif mistral_url:
        url = mistral_url
        sources["url"] = "VALHALLA_MISTRAL_URL"
    else:
        url = _chat_url(DEFAULT_HOST, DEFAULT_PORT)
        sources["url"] = "default"

    parsed = urlparse(url)
    host = parsed.hostname or DEFAULT_HOST
    if parsed.port is not None:
        port = parsed.port
    elif parsed.scheme == "https":
        port = 443
    elif parsed.scheme == "http":
        port = 80
    else:
        port = DEFAULT_PORT

    return {
        "enabled": enabled(),
        "url": url,
        "host": host,
        "port": port,
        "model": model,
        "source": sources,
        "config_path": str(path) if (path := _config_path()) is not None else None,
    }


def origin(url: str | None = None) -> str:
    """Scheme and netloc of a chat-completions URL, used for ``/health``."""
    parsed = urlparse(url or settings()["url"])
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


def health(timeout: float = 3.0) -> bool:
    if not enabled():
        return False
    try:
        with urlopen(origin() + "/health", timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (OSError, URLError, ValueError):
        return False


def _http_error(status: int, raw: bytes, cfg: dict[str, Any]) -> str:
    text = raw.decode("utf-8", "replace") if raw else ""
    hint = ""
    lower = text.lower()
    if status == 400:
        if any(token in lower for token in ("n_ctx", "context", "too long", "exceed", "token")):
            hint = (
                " (possible context-window limit of the attached decode head; "
                "n_ctx is not raised here)"
            )
        else:
            hint = (
                " (HTTP 400; if the prompt is long, this may be a "
                "context-window limit of the attached head)"
            )
    excerpt = text.strip().replace("\n", " ")[:240]
    suffix = f": {excerpt}" if excerpt else ""
    return f"Local judge returned HTTP {status}{hint}{suffix}"


def chat_completions(payload: dict[str, Any], *, timeout: float = 50.0) -> dict[str, Any]:
    """POST an OpenAI-compatible chat payload to the attached decode head.

    Raises ``RuntimeError`` on a non-200 response or a transport failure.
    This is llama.cpp (or compatible) prompting, not native Fate forward.
    """
    cfg = settings()
    if not cfg["enabled"]:
        raise RuntimeError("Decode head is disabled")
    body_payload = dict(payload)
    if not body_payload.get("model"):
        body_payload["model"] = cfg["model"]
    data = json.dumps(body_payload).encode()
    request = Request(
        cfg["url"],
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as resp:
            raw = resp.read(256_000)
            if resp.status != 200:
                raise RuntimeError(_http_error(resp.status, raw, cfg))
            body = json.loads(raw)
    except HTTPError as exc:
        raw = exc.read(256_000) if exc.fp is not None else b""
        raise RuntimeError(_http_error(exc.code, raw, cfg)) from exc
    except RuntimeError:
        raise
    except (OSError, URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"Decode head request failed at {cfg['url']}: {exc}") from exc
    if not isinstance(body, dict):
        raise RuntimeError("Decode head returned a non-object JSON body")
    return body


def message_text(body: dict[str, Any]) -> str:
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Decode head returned no message content") from exc
    if not isinstance(text, str):
        raise RuntimeError("Decode head returned non-text message content")
    return text
