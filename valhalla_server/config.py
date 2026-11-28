"""Paths and settings for the server-side Valhalla pipeline.

Every machine-specific location comes from the environment. A ``.env`` file
at the repo root (or ``$VALHALLA_ENV_FILE``) is read first; variables that are
already set in the real environment win. Defaults are repo-relative (or under
the user's home for secrets) so a fresh checkout never points into one developer's
machine-specific tree. See ``.env.example``.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path) -> dict[str, str]:
    """Minimal stdlib .env reader: KEY=VALUE lines, # comments, optional
    surrounding quotes. Never overrides variables already in os.environ.
    Returns the pairs it applied."""
    applied: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return applied
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied


ENV_FILE = Path(os.environ.get("VALHALLA_ENV_FILE", str(ROOT / ".env")))
load_dotenv(ENV_FILE)


def _path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else default


def _venv_python(venv: Path) -> Path:
    win = venv / "Scripts" / "python.exe"
    return win if os.name == "nt" or win.exists() else venv / "bin" / "python"


# Valhalla main checkout (engines are built here; sibling of this repo by default).
VALHALLA_HOME = _path("VALHALLA_HOME", ROOT.parent / "Valhalla-main")
VENV_PY = _path("VALHALLA_VENV_PY", _venv_python(VALHALLA_HOME / ".venv-llm"))
BASE_MODEL = str(_path("VALHALLA_BASE_MODEL", ROOT / "models" / "Qwen2.5-0.5B-Instruct"))

DATA = _path("VALHALLA_DATA", ROOT / "data")
VAULT = DATA / "vault"
JOBS = DATA / "jobs"
BUILDS = DATA / "builds"
REGISTRY = DATA / "models.json"
RUNTIME_ENC = ROOT / "runtime"
CACHE = _path("VALHALLA_CACHE", RUNTIME_ENC / ".cache")

# Tenancy: API keys / usage, and persisted Fate sessions (stdlib sqlite3).
TENANCY_DB = _path("VALHALLA_TENANCY_DB", DATA / "tenancy.db")
SESSION_DB = _path("VALHALLA_SESSION_DB", DATA / "sessions.db")
# Default token bucket per API key (requests per minute, burst size).
RATE_PER_MIN = float(os.environ.get("VALHALLA_RATE_PER_MIN", "60"))
RATE_BURST = int(os.environ.get("VALHALLA_RATE_BURST", "10"))

ENGINES = (
    "valhalla_base.exe",
    "valhalla_model_fate.exe",
    "valhalla_free_multimodal_incubate.exe",
    "valhalla_trimodal_incubate.exe",
    "valhalla_fused_lm.exe",
)

# Newer deployment pattern (valhalla-unified-core, 2026-07): ValhallaBase is
# the body, the LM is only a decode head. Internal Rust HTTP runtime port.
INTERNAL_PORT = int(os.environ.get("VALHALLA_INTERNAL_PORT", "8787"))

HOST = os.environ.get("VALHALLA_SERVER_HOST", "127.0.0.1")
PORT = int(os.environ.get("VALHALLA_SERVER_PORT", "8780"))
# Legacy single operator key. Maps to tenant "default" with admin rights.
API_KEY = os.environ.get("VALHALLA_SERVER_KEY", "").strip()

# Fitted mode is an experimental external signal formula; no decoder required.
ANSWER_POLICY = os.environ.get("VALHALLA_ANSWER_POLICY", "strict").strip()
FATE_SIGNAL_MODEL = _path("VALHALLA_FATE_SIGNAL_MODEL", ROOT / "valhalla_server" / "models" / "fate_signal_v1.json")

# Automated model processing (modelops): decode-head toolchain.
LLAMA_BIN = _path("VALHALLA_LLAMA_BIN", ROOT / "tools" / "llama.cpp")
LLAMA_SRC = _path("VALHALLA_LLAMA_SRC", ROOT / "tools" / "llama-src")
DECODE_HEADS = DATA / "decode_heads.json"
HEAD_HOST = os.environ.get("VALHALLA_HEAD_HOST", "127.0.0.1")
HEAD_PORT = int(os.environ.get("VALHALLA_HEAD_PORT", "18080"))
# Official evidence LM attachment is valhalla_server.model_binding
# (VALHALLA_MODEL + VALHALLA_MODEL_BASE_URL, or bind()). See
# docs/MODEL_BINDING.md. HEAD_HOST/PORT and LLAMA_* remain modelops
# tooling only; they are not the official path surface.

# Media encoders (multimodal ingest).
SD_PY = _path("VALHALLA_SD_PY", ROOT / "models" / ".venv-sd" / "Scripts" / "python.exe")
CLIP_VISION = _path("VALHALLA_CLIP_VISION", ROOT / "models" / "ip-adapter" / "models" / "image_encoder")

# VALENC1 key. Default lives outside the repo so it can never be committed.
KEY_FILE = _path("VALHALLA_KEY_FILE", Path.home() / ".valhalla" / "valhalla-key.bin")
