"""Official adaptivity-and-binding interface for one replaceable LM.

Valhalla is the body. Official evidence stages that need a language model
use exactly one bound model, obtained and called through this module.
Binding or switching models also goes through this module. Official code
must not call llama.cpp, llama-server, or ``mistral_head`` APIs directly.

A binding names a model and how to reach it. The implemented transport is
``openai_compatible``: any server that speaks the OpenAI chat-completions
shape (vLLM, TensorRT-LLM, a local proxy, or other). That transport is
not a llama.cpp-specific product surface, and this interface is not a
native Fate hidden-state forward.

Public API
----------
``Binding``     model + base_url + protocol
``bind()``      set the process-global official model
``bind_local()`` bind an already-local model (no vault, no gateway)
``unbind()``    clear an explicit bind (config/env may still resolve)
``current()``   the one bound official model
``status()``    safe snapshot for traces (no secrets)
``health()``    liveness of the bound endpoint
``complete()``  official completion call
``token_count()`` optional prompt-size helper (tokenizer endpoint or fallback)

Configure with ``bind()``, or ``VALHALLA_MODEL`` + ``VALHALLA_MODEL_BASE_URL``
(+ optional ``VALHALLA_MODEL_PROTOCOL``), or a JSON file at
``VALHALLA_MODEL_BINDING`` / ``data/model_binding.json``.
See ``docs/MODEL_BINDING.md``.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import Request, urlopen

DEFAULT_PROTOCOL = "openai_compatible"
SUPPORTED_PROTOCOLS = frozenset({DEFAULT_PROTOCOL})
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_FILE = _REPO_ROOT / "data" / "model_binding.json"
_LOCK = threading.RLock()
_EXPLICIT: Binding | None = None


class UnboundModelError(RuntimeError):
    """Official path has no bound model."""


class UnsupportedProtocolError(RuntimeError):
    """Binding protocol is recognized as a slot, but not implemented here."""


@dataclass(frozen=True)
class Binding:
    """One official model attachment.

    ``base_url`` is the API root (for OpenAI-compatible servers, typically
    ending in ``/v1``). A full ``.../chat/completions`` URL is also accepted
    and normalized to the root. ``protocol`` selects a transport; it is not
    a vendor or engine-body name.
    """

    model: str
    base_url: str
    protocol: str = DEFAULT_PROTOCOL
    source: str = "explicit"

    def __post_init__(self) -> None:
        model = (self.model or "").strip()
        base = _normalize_base_url(self.base_url or "")
        protocol = (self.protocol or DEFAULT_PROTOCOL).strip() or DEFAULT_PROTOCOL
        if not model:
            raise ValueError("Binding.model is required")
        if not base:
            raise ValueError("Binding.base_url is required")
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "base_url", base)
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "source", (self.source or "explicit").strip() or "explicit")


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    usage: dict[str, Any] | None
    raw: dict[str, Any]
    binding: Binding


def _normalize_base_url(url: str) -> str:
    text = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text.rstrip("/")


def _origin(base_url: str) -> str:
    parsed = urlparse(base_url)
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


def _coerce(value: Binding | dict[str, Any] | None = None, *, default_source: str = "explicit", **kwargs: Any) -> Binding:
    if value is not None and kwargs:
        raise TypeError("Pass either a Binding/dict or keyword fields, not both")
    if isinstance(value, Binding):
        return value
    data = dict(value) if isinstance(value, dict) else dict(kwargs)
    if "source" not in data:
        data["source"] = default_source
    return Binding(
        model=str(data.get("model") or ""),
        base_url=str(data.get("base_url") or data.get("url") or ""),
        protocol=str(data.get("protocol") or DEFAULT_PROTOCOL),
        source=str(data.get("source") or default_source),
    )


def bind(binding: Binding | dict[str, Any] | None = None, **kwargs: Any) -> Binding:
    """Set the process-global official model. Official stages use this one model."""
    global _EXPLICIT
    resolved = _coerce(binding, default_source="explicit", **kwargs)
    if resolved.protocol not in SUPPORTED_PROTOCOLS:
        raise UnsupportedProtocolError(
            f"Protocol {resolved.protocol!r} is not implemented. "
            f"Supported transports: {sorted(SUPPORTED_PROTOCOLS)}"
        )
    with _LOCK:
        _EXPLICIT = resolved
        return _EXPLICIT


def unbind() -> None:
    """Clear an explicit ``bind()``. File/env resolution may still apply."""
    global _EXPLICIT
    with _LOCK:
        _EXPLICIT = None


def bind_local(
    model: str | None = None,
    base_url: str | None = None,
    protocol: str | None = None,
) -> Binding:
    """Bind a model that is already running locally.

    This is the official local attachment path. It does not start a gateway,
    does not call ``serve()``, and does not decrypt or load a built-in vault
    model (valhalla-fused-v1 / unified-core-v1). Boost does not ship an
    official bundled LM; the caller supplies a local model and URL, or
    ``VALHALLA_MODEL`` + ``VALHALLA_MODEL_BASE_URL``.
    """
    chosen_model = (model or os.environ.get("VALHALLA_MODEL") or "").strip()
    chosen_url = (base_url or os.environ.get("VALHALLA_MODEL_BASE_URL") or "").strip()
    chosen_protocol = (protocol or os.environ.get("VALHALLA_MODEL_PROTOCOL") or DEFAULT_PROTOCOL).strip() or DEFAULT_PROTOCOL
    if not chosen_model or not chosen_url:
        raise UnboundModelError(
            "bind_local requires model and base_url, or VALHALLA_MODEL and "
            "VALHALLA_MODEL_BASE_URL. There is no built-in official model."
        )
    return bind(Binding(
        model=chosen_model,
        base_url=chosen_url,
        protocol=chosen_protocol,
        source="local",
    ))


def _file_path() -> Path | None:
    specified = os.environ.get("VALHALLA_MODEL_BINDING", "").strip()
    if specified:
        return Path(specified)
    if _DEFAULT_FILE.is_file():
        return _DEFAULT_FILE
    return None


def _from_file() -> Binding | None:
    path = _file_path()
    if path is None:
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, TypeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        return _coerce(raw, default_source="config_file")
    except (TypeError, ValueError):
        return None


def _from_official_env() -> Binding | None:
    model = os.environ.get("VALHALLA_MODEL", "").strip()
    base = os.environ.get("VALHALLA_MODEL_BASE_URL", "").strip()
    protocol = os.environ.get("VALHALLA_MODEL_PROTOCOL", "").strip() or DEFAULT_PROTOCOL
    if model and base:
        return Binding(model=model, base_url=base, protocol=protocol, source="VALHALLA_MODEL")
    return None


def _from_deprecated_env() -> Binding | None:
    """Temporary fallback for older knobs. Not the official surface."""
    model = (
        os.environ.get("VALHALLA_DECODE_HEAD_MODEL", "").strip()
        or os.environ.get("VALHALLA_COMPLETION_MODEL", "").strip()
        or os.environ.get("VALHALLA_MISTRAL_MODEL", "").strip()
    )
    url = os.environ.get("VALHALLA_DECODE_HEAD_URL", "").strip()
    if not url:
        host = (
            os.environ.get("VALHALLA_DECODE_HEAD_HOST", "").strip()
            or os.environ.get("VALHALLA_HEAD_HOST", "").strip()
            or "127.0.0.1"
        )
        port = (
            os.environ.get("VALHALLA_DECODE_HEAD_PORT", "").strip()
            or os.environ.get("VALHALLA_COMPLETION_PORT", "").strip()
        )
        if port:
            url = f"http://{host}:{port}/v1"
    if not url:
        url = os.environ.get("VALHALLA_MISTRAL_URL", "").strip()
    if model and url:
        return Binding(model=model, base_url=url, protocol=DEFAULT_PROTOCOL, source="deprecated_env")
    return None


def resolve() -> Binding | None:
    """Return the official binding without requiring one to exist."""
    with _LOCK:
        if _EXPLICIT is not None:
            return _EXPLICIT
    return _from_official_env() or _from_file() or _from_deprecated_env()


def current() -> Binding:
    """The one bound official model. Raises if nothing is bound."""
    binding = resolve()
    if binding is None:
        raise UnboundModelError(
            "No official model is bound. Call valhalla_server.model_binding.bind() "
            "or set VALHALLA_MODEL and VALHALLA_MODEL_BASE_URL "
            "(see docs/MODEL_BINDING.md)."
        )
    if binding.protocol not in SUPPORTED_PROTOCOLS:
        raise UnsupportedProtocolError(
            f"Protocol {binding.protocol!r} is not implemented. "
            f"Supported transports: {sorted(SUPPORTED_PROTOCOLS)}"
        )
    return binding


def status(*, optional: bool = False) -> dict[str, Any] | None:
    """Safe snapshot for traces and logs. Never includes secrets."""
    binding = resolve() if optional else current()
    if binding is None:
        return None
    return {
        "model": binding.model,
        "base_url": binding.base_url,
        "protocol": binding.protocol,
        "source": binding.source,
        "bound": True,
    }


def mark_engine_probe(row: dict[str, Any]) -> dict[str, Any]:
    """Stamp the official bound LM on a Fate-probe row.

    When the official path uses bound_fate, the row already comes from
    complete() on the bound model (probe_backend=bound_model). This stamp
    still records identity. It is not a claim of ValhallaBase hidden-state
    forward on the bound model.
    """
    info = status(optional=True)
    if not isinstance(row, dict) or not info:
        return row
    return {**row, "official_model": info}


def _http_error(status_code: int, raw: bytes) -> str:
    text = raw.decode("utf-8", "replace") if raw else ""
    hint = ""
    lower = text.lower()
    if status_code == 400:
        if any(token in lower for token in ("n_ctx", "context", "too long", "exceed", "token")):
            hint = " (possible context-window limit of the bound model; n_ctx is not raised here)"
        else:
            hint = " (HTTP 400; if the prompt is long, this may be a context-window limit of the bound model)"
    excerpt = text.strip().replace("\n", " ")[:240]
    suffix = f": {excerpt}" if excerpt else ""
    return f"Local judge returned HTTP {status_code}{hint}{suffix}"


def _chat_url(binding: Binding) -> str:
    return binding.base_url.rstrip("/") + "/chat/completions"


def health(timeout: float = 3.0, *, binding: Binding | None = None) -> bool:
    try:
        target = binding or current()
    except (UnboundModelError, UnsupportedProtocolError, ValueError):
        return False
    origin = _origin(target.base_url)
    candidates = (f"{origin}/health", f"{target.base_url.rstrip('/')}/models")
    for url in candidates:
        try:
            with urlopen(url, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True
        except (OSError, URLError, ValueError):
            continue
    return False


def token_count(text: str, *, binding: Binding | None = None, timeout: float = 10.0) -> int:
    """Estimate tokens for packing official Fate probe batches.

    Tries the bound server's tokenizer endpoint if it has one. If that
    endpoint is absent, falls back to a conservative character heuristic
    so prompts stay under the bound model's window. This is a size helper,
    not a llama.cpp product API, and it does not raise n_ctx.
    """
    target = binding or current()
    origin = _origin(target.base_url)
    url = f"{origin}/tokenize"
    try:
        request = Request(
            url,
            data=json.dumps({"content": text if isinstance(text, str) else ""}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=timeout) as resp:
            raw = resp.read(1_000_000)
            if 200 <= resp.status < 300:
                body = json.loads(raw)
                tokens = body.get("tokens") if isinstance(body, dict) else None
                if isinstance(tokens, list):
                    return len(tokens)
    except (OSError, URLError, TimeoutError, HTTPError, json.JSONDecodeError, ValueError, UnboundModelError):
        pass
    # Conservative: assume short tokens so batches stay inside n_ctx=2048.
    return max(1, (len(text or "") + 1) // 2)


def complete(
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 192,
    response_format: dict[str, Any] | None = None,
    timeout: float = 50.0,
    stream: bool = False,
    extra: dict[str, Any] | None = None,
    binding: Binding | None = None,
) -> Completion:
    """Official completion against the one bound model.

    This is a backend-agnostic chat call, not native Fate hidden-state forward.
    """
    target = binding or current()
    if target.protocol != DEFAULT_PROTOCOL:
        raise UnsupportedProtocolError(
            f"Protocol {target.protocol!r} is not implemented. "
            f"Supported transports: {sorted(SUPPORTED_PROTOCOLS)}"
        )
    payload: dict[str, Any] = {
        "model": target.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode()
    request = Request(
        _chat_url(target),
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as resp:
            raw = resp.read(256_000)
            if resp.status != 200:
                raise RuntimeError(_http_error(resp.status, raw))
            body = json.loads(raw)
    except HTTPError as exc:
        raw = exc.read(256_000) if exc.fp is not None else b""
        raise RuntimeError(_http_error(exc.code, raw)) from exc
    except RuntimeError:
        raise
    except (OSError, URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"Bound model request failed at {_chat_url(target)}: {exc}") from exc
    if not isinstance(body, dict):
        raise RuntimeError("Bound model returned a non-object JSON body")
    try:
        text = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Bound model returned no message content") from exc
    if not isinstance(text, str):
        raise RuntimeError("Bound model returned non-text message content")
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else None
    reported = body.get("model") if isinstance(body.get("model"), str) and body.get("model") else target.model
    return Completion(text=text, model=reported, usage=usage, raw=body, binding=target)


def snapshot(binding: Binding | None = None) -> dict[str, Any]:
    """JSON-safe public fields of a binding."""
    target = binding or current()
    return asdict(target)
