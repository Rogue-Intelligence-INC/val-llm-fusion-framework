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
``Binding``       model + base_url + protocol (+ optional api_key)
``bind()``        set the process-global official model
``bind_local()``  bind an already-local model (no vault, no gateway)
``bind_profile()`` bind a named local profile (``official`` / ``smoke``)
``unbind()``      clear an explicit bind (config/env may still resolve)
``ensure_bound()`` resolve or bind from env/profile; raise if still unbound
``current()``     the one bound official model
``status()``      safe snapshot for traces (no secrets)
``health()``      liveness of the bound endpoint
``list_models()`` OpenAI-compatible ``/models`` discovery
``complete()``    official completion call (timeout / retry / finish_reason)
``token_count()`` optional prompt-size helper (tokenizer endpoint or fallback)

Configure with ``bind()``, or ``VALHALLA_MODEL`` + ``VALHALLA_MODEL_BASE_URL``
(+ optional ``VALHALLA_MODEL_PROTOCOL`` / ``VALHALLA_MODEL_API_KEY`` /
``VALHALLA_MODEL_TIMEOUT`` / ``VALHALLA_MODEL_RETRIES`` /
``VALHALLA_MODEL_PROFILE``), or a JSON file at ``VALHALLA_MODEL_BINDING`` /
``data/model_binding.json``. See ``docs/MODEL_BINDING.md``.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlunparse
from urllib.request import Request, urlopen

DEFAULT_PROTOCOL = "openai_compatible"
SUPPORTED_PROTOCOLS = frozenset({DEFAULT_PROTOCOL})
DEFAULT_TIMEOUT = 50.0
DEFAULT_RETRIES = 2
DEFAULT_READ_LIMIT = 4_000_000
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_FILE = _REPO_ROOT / "data" / "model_binding.json"
_LOCK = threading.RLock()
_EXPLICIT: Binding | None = None

# Named local attachments for fast swap without editing call sites.
# ``official`` = Valhalla-modified 24B; ``smoke`` = tiny Qwen for CI/speed.
PROFILES: dict[str, dict[str, str]] = {
    "official": {
        "model": "mistral-24b-valhalla-q4",
        "base_url": "http://127.0.0.1:18082/v1",
        "protocol": DEFAULT_PROTOCOL,
    },
    "smoke": {
        "model": "qwen2.5-0.5b",
        "base_url": "http://127.0.0.1:18083/v1",
        "protocol": DEFAULT_PROTOCOL,
    },
}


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
    a vendor or engine-body name. ``api_key`` is optional and never returned
    by ``status()`` / ``snapshot()``.
    """

    model: str
    base_url: str
    protocol: str = DEFAULT_PROTOCOL
    source: str = "explicit"
    api_key: str | None = None

    def __post_init__(self) -> None:
        model = (self.model or "").strip()
        base = _normalize_base_url(self.base_url or "")
        protocol = (self.protocol or DEFAULT_PROTOCOL).strip() or DEFAULT_PROTOCOL
        if not model:
            raise ValueError("Binding.model is required")
        if not base:
            raise ValueError("Binding.base_url is required")
        key = (self.api_key or "").strip() or None
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "base_url", base)
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "source", (self.source or "explicit").strip() or "explicit")
        object.__setattr__(self, "api_key", key)


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    usage: dict[str, Any] | None
    raw: dict[str, Any]
    binding: Binding
    finish_reason: str | None = None


def _normalize_base_url(url: str) -> str:
    text = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text.rstrip("/")


def _origin(base_url: str) -> str:
    parsed = urlparse(base_url)
    return urlunparse((parsed.scheme, parsed.netloc, "", "", "", ""))


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def _request_timeout(explicit: float | None = None) -> float:
    if explicit is not None and explicit > 0:
        return float(explicit)
    return _env_float("VALHALLA_MODEL_TIMEOUT", DEFAULT_TIMEOUT)


def _request_retries(explicit: int | None = None) -> int:
    if explicit is not None and explicit >= 0:
        return int(explicit)
    return _env_int("VALHALLA_MODEL_RETRIES", DEFAULT_RETRIES)


def _headers(binding: Binding, *, content_type: bool = False) -> dict[str, str]:
    headers: dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = "application/json"
    key = binding.api_key or os.environ.get("VALHALLA_MODEL_API_KEY", "").strip() or None
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _coerce(value: Binding | dict[str, Any] | None = None, *, default_source: str = "explicit", **kwargs: Any) -> Binding:
    if value is not None and kwargs:
        raise TypeError("Pass either a Binding/dict or keyword fields, not both")
    if isinstance(value, Binding):
        return value
    data = dict(value) if isinstance(value, dict) else dict(kwargs)
    if "source" not in data:
        data["source"] = default_source
    api_key = data.get("api_key")
    if api_key is None:
        api_key = os.environ.get("VALHALLA_MODEL_API_KEY", "").strip() or None
    return Binding(
        model=str(data.get("model") or ""),
        base_url=str(data.get("base_url") or data.get("url") or ""),
        protocol=str(data.get("protocol") or DEFAULT_PROTOCOL),
        source=str(data.get("source") or default_source),
        api_key=str(api_key) if api_key else None,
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
    api_key: str | None = None,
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
    chosen_key = (api_key if api_key is not None else os.environ.get("VALHALLA_MODEL_API_KEY", "")).strip() or None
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
        api_key=chosen_key,
    ))


def bind_profile(name: str | None = None) -> Binding:
    """Bind a named local profile (``official`` or ``smoke``).

    ``smoke`` targets a small local model for fast iteration. Profile fields
    can be overridden by ``VALHALLA_MODEL`` / ``VALHALLA_MODEL_BASE_URL`` when
    those env vars are set together with the profile name.
    """
    chosen = (name or os.environ.get("VALHALLA_MODEL_PROFILE") or "official").strip().lower()
    if chosen not in PROFILES:
        raise ValueError(f"Unknown model profile {chosen!r}; known: {sorted(PROFILES)}")
    base = dict(PROFILES[chosen])
    env_model = os.environ.get("VALHALLA_MODEL", "").strip()
    env_url = os.environ.get("VALHALLA_MODEL_BASE_URL", "").strip()
    if env_model:
        base["model"] = env_model
    if env_url:
        base["base_url"] = env_url
    env_protocol = os.environ.get("VALHALLA_MODEL_PROTOCOL", "").strip()
    if env_protocol:
        base["protocol"] = env_protocol
    return bind(Binding(
        model=base["model"],
        base_url=base["base_url"],
        protocol=base.get("protocol") or DEFAULT_PROTOCOL,
        source=f"profile:{chosen}",
        api_key=os.environ.get("VALHALLA_MODEL_API_KEY", "").strip() or None,
    ))


def ensure_bound(*, profile: str | None = None, require_health: bool = False) -> Binding:
    """Return the current binding, or bind from env/profile if unbound.

    Resolution order when nothing is bound yet: explicit env pair, config
    file, deprecated env, then ``VALHALLA_MODEL_PROFILE`` / ``profile``.
    """
    existing = resolve()
    if existing is not None:
        if existing.protocol not in SUPPORTED_PROTOCOLS:
            raise UnsupportedProtocolError(
                f"Protocol {existing.protocol!r} is not implemented. "
                f"Supported transports: {sorted(SUPPORTED_PROTOCOLS)}"
            )
        target = existing
    else:
        profile_name = (profile or os.environ.get("VALHALLA_MODEL_PROFILE") or "").strip()
        if profile_name:
            target = bind_profile(profile_name)
        else:
            raise UnboundModelError(
                "No official model is bound. Call valhalla_server.model_binding.bind() "
                "or set VALHALLA_MODEL and VALHALLA_MODEL_BASE_URL, or "
                "VALHALLA_MODEL_PROFILE=smoke|official (see docs/MODEL_BINDING.md)."
            )
    if require_health and not health(binding=target):
        raise RuntimeError(
            f"Bound model unhealthy: model={target.model!r} base_url={target.base_url!r}"
        )
    return target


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
    api_key = os.environ.get("VALHALLA_MODEL_API_KEY", "").strip() or None
    if model and base:
        return Binding(
            model=model,
            base_url=base,
            protocol=protocol,
            source="VALHALLA_MODEL",
            api_key=api_key,
        )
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
        "has_api_key": bool(binding.api_key or os.environ.get("VALHALLA_MODEL_API_KEY", "").strip()),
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


def _models_url(binding: Binding) -> str:
    return binding.base_url.rstrip("/") + "/models"


def _read_body(resp: Any, limit: int = DEFAULT_READ_LIMIT) -> bytes:
    return resp.read(limit)


def _urlopen_json(
    request: Request,
    *,
    timeout: float,
    retries: int = 0,
) -> tuple[int, dict[str, Any] | list[Any] | None, bytes]:
    """GET/POST with limited retries on transient network/5xx failures."""
    attempts = max(1, retries + 1)
    last_exc: BaseException | None = None
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=timeout) as resp:
                raw = _read_body(resp)
                status_code = int(resp.status)
                if status_code >= 500 and attempt + 1 < attempts:
                    time.sleep(min(2.0, 0.25 * (2 ** attempt)))
                    continue
                if not raw:
                    return status_code, None, raw
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Bound model returned non-JSON body: {exc}") from exc
                return status_code, body, raw
        except HTTPError as exc:
            raw = _read_body(exc) if exc.fp is not None else b""
            if exc.code >= 500 and attempt + 1 < attempts:
                time.sleep(min(2.0, 0.25 * (2 ** attempt)))
                last_exc = exc
                continue
            raise RuntimeError(_http_error(exc.code, raw)) from exc
        except (TimeoutError, URLError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(min(2.0, 0.25 * (2 ** attempt)))
                continue
            raise RuntimeError(f"Bound model request failed at {request.full_url}: {exc}") from exc
    raise RuntimeError(f"Bound model request failed at {request.full_url}: {last_exc}")


def health(timeout: float = 3.0, *, binding: Binding | None = None) -> bool:
    try:
        target = binding or current()
    except (UnboundModelError, UnsupportedProtocolError, ValueError):
        return False
    origin = _origin(target.base_url)
    candidates = (f"{origin}/health", _models_url(target))
    headers = _headers(target)
    for url in candidates:
        try:
            request = Request(url, headers=headers, method="GET")
            with urlopen(request, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True
        except (OSError, URLError, ValueError, TimeoutError, HTTPError):
            continue
    return False


def list_models(
    *,
    binding: Binding | None = None,
    timeout: float | None = None,
) -> list[dict[str, Any]]:
    """List models advertised by the bound OpenAI-compatible endpoint."""
    target = binding or current()
    request = Request(_models_url(target), headers=_headers(target), method="GET")
    status_code, body, raw = _urlopen_json(
        request,
        timeout=_request_timeout(timeout if timeout is not None else 10.0),
        retries=0,
    )
    if status_code != 200:
        raise RuntimeError(_http_error(status_code, raw))
    if not isinstance(body, dict):
        raise RuntimeError("Bound model /models returned a non-object JSON body")
    data = body.get("data")
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    models = body.get("models")
    if isinstance(models, list):
        out: list[dict[str, Any]] = []
        for row in models:
            if isinstance(row, dict):
                mid = row.get("id") or row.get("model") or row.get("name")
                out.append({"id": mid, **row} if mid else row)
        return out
    return []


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
            headers=_headers(target, content_type=True),
            method="POST",
        )
        with urlopen(request, timeout=timeout) as resp:
            raw = _read_body(resp, 1_000_000)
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
    timeout: float | None = None,
    retries: int | None = None,
    stream: bool = False,
    extra: dict[str, Any] | None = None,
    binding: Binding | None = None,
) -> Completion:
    """Official completion against the one bound model.

    This is a backend-agnostic chat call, not native Fate hidden-state forward.
    Transient network/5xx failures retry ``retries`` times (default from
    ``VALHALLA_MODEL_RETRIES``, else 2). Timeout defaults to
    ``VALHALLA_MODEL_TIMEOUT`` or 50s.
    """
    target = binding or current()
    if target.protocol != DEFAULT_PROTOCOL:
        raise UnsupportedProtocolError(
            f"Protocol {target.protocol!r} is not implemented. "
            f"Supported transports: {sorted(SUPPORTED_PROTOCOLS)}"
        )
    if stream:
        raise ValueError("model_binding.complete does not support stream=True")
    payload: dict[str, Any] = {
        "model": target.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode()
    request = Request(
        _chat_url(target),
        data=data,
        headers=_headers(target, content_type=True),
        method="POST",
    )
    try:
        status_code, body, raw = _urlopen_json(
            request,
            timeout=_request_timeout(timeout),
            retries=_request_retries(retries),
        )
    except RuntimeError:
        raise
    except Exception as exc:  # noqa: BLE001 — surface as bound-model failure
        raise RuntimeError(f"Bound model request failed at {_chat_url(target)}: {exc}") from exc
    if status_code != 200:
        raise RuntimeError(_http_error(status_code, raw))
    if not isinstance(body, dict):
        raise RuntimeError("Bound model returned a non-object JSON body")
    try:
        choice0 = body["choices"][0]
        text = choice0["message"]["content"]
        finish_reason = choice0.get("finish_reason") if isinstance(choice0, dict) else None
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Bound model returned no message content") from exc
    if not isinstance(text, str):
        raise RuntimeError("Bound model returned non-text message content")
    if finish_reason is not None and not isinstance(finish_reason, str):
        finish_reason = str(finish_reason)
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else None
    reported = body.get("model") if isinstance(body.get("model"), str) and body.get("model") else target.model
    return Completion(
        text=text,
        model=reported,
        usage=usage,
        raw=body,
        binding=target,
        finish_reason=finish_reason,
    )


def snapshot(binding: Binding | None = None) -> dict[str, Any]:
    """JSON-safe public fields of a binding (api_key redacted)."""
    target = binding or current()
    data = asdict(target)
    data.pop("api_key", None)
    data["has_api_key"] = bool(target.api_key or os.environ.get("VALHALLA_MODEL_API_KEY", "").strip())
    return data
