"""Internal ValhallaBase runtime (newer unified-core deployment pattern).

ValhallaBase is the body; the baked LM is only a decode head. The gateway
decrypts valhalla_base.exe from its VALENC1 copy, runs `serve` on an
internal port, and talks valhalla-base-v1 to it. The subprocess is stopped
when this process exits (runtime.on_shutdown, before plaintext cleanup).
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.request

from valhalla_server import config, runtime
from valhalla_server.config import INTERNAL_PORT, ROOT
from valhalla_server.sessions import SessionKey, SessionStore, as_key

_proc: subprocess.Popen | None = None
_lock = threading.Lock()
# Sessions are keyed by SessionKey(tenant, session_id, model) and persisted
# in sqlite (see sessions.py). A bare model id still works and means
# tenant/session "default" (single-tenant legacy behavior).
_store: SessionStore | None = None
_store_lock = threading.Lock()


def store() -> SessionStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = SessionStore(config.SESSION_DB)
        return _store


def configure_store(new_store: SessionStore | None) -> None:
    """Swap the session store (tests, alternate DB path)."""
    global _store
    with _store_lock:
        _store = new_store


def session_lock(key: object) -> threading.RLock:
    return store().lock_for(key)


def _health() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{INTERNAL_PORT}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def start(lm_model_dir: str) -> bool:
    global _proc
    with _lock:
        if _proc is not None and _proc.poll() is None and _health():
            return True
        try:
            exe = runtime.engine("valhalla_base.exe")
        except Exception:
            return False
        env = {
            **os.environ,
            "VALHALLA_LM_MODEL": lm_model_dir,
            "VALHALLA_DYNAMIC_CORPUS_FRAGMENTS": "1",
            "VALHALLA_QA_PASSIVE_FATE": os.environ.get("VALHALLA_QA_PASSIVE_FATE", "1"),
            "VALHALLA_FATE_PULSE_SCOPE": os.environ.get("VALHALLA_FATE_PULSE_SCOPE", "segment"),
            "VALHALLA_NATIVE_CONFLICT_GATE": os.environ.get("VALHALLA_NATIVE_CONFLICT_GATE", "1"),
            # Bundling (fate_link): measured 40 -> 5 fragments, wire -20%,
            # QA unchanged (tests/measure_fate_link.py). Default group 2
            # only halves the count; 8 is the adopted operating point.
            "VALHALLA_FATE_LINK_MAX_GROUP": os.environ.get(
                "VALHALLA_FATE_LINK_MAX_GROUP", "8"),
        }
        _proc = subprocess.Popen(
            [str(exe), "serve", "--port", str(INTERNAL_PORT)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        runtime.on_shutdown(stop)
        for _ in range(60):
            if _health():
                return True
            if _proc.poll() is not None:
                return False
            time.sleep(0.5)
        return False


def stop() -> None:
    global _proc
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=5)
        except Exception:
            _proc.kill()
    _proc = None


def infer(payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{INTERNAL_PORT}/v1/infer",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if not isinstance(body, dict):
        raise RuntimeError("ValhallaBase 返回的不是 JSON。")
    return body


def chat_config(lm_model_dir: str) -> dict:
    """Production knobs from the unified-core stack table, completed with the
    hybrid routing policy from valhalla-transformer (open->LM decode,
    mcq->max-pick of structure/LM tracks, Fate warmup + orchestration on)."""
    return {
        "decode": "hybrid",
        "lm_model": lm_model_dir,
        "follow_up_decode": "native_follow_up_aware",
        "fate_ingress_routing": "quad_cycle",
        "fate_qa_feedback": True,
        "core_fusion": True,
        "open_fate": True,
        "answer_mix": "mixed",
        "mcq_decode": "max_pick",
        "incubation_cycles": 2,
        "fate_orchestrate": True,
        "fate_warmup_enabled": True,
        "use_cpu": False,
        "proactive_enabled": True,
        "max_new": 128,
    }


def slim_session(session: dict) -> dict:
    """Wire dedupe (main-project redundancy-removal discipline): the
    engine's HTTP paths rebuild state from `snapshot` + `corpus` and
    never read the top-level `fragments` copy, which duplicates
    `snapshot.fragments` byte for byte (~half the wire size). Empty it
    (serde-defaulted engine-side), drop any rollback stack, and cap
    question history at 32, mirroring valhalla_base.py's
    slim_session_for_wire."""
    out = dict(session)
    snap = out.get("snapshot")
    if isinstance(snap, dict) and snap.get("fragments"):
        out["fragments"] = []
    out.pop("fate_rollback_stack", None)
    qh = out.get("question_history")
    if isinstance(qh, list) and len(qh) > 32:
        out["question_history"] = qh[-32:]
    return out


LINK_MIN_FRAGMENTS = int(os.environ.get("VALHALLA_LINK_MIN_FRAGMENTS", "16"))


def link_session(session: dict | None, config: dict) -> dict | None:
    """Bundle a session's seg fragments into link chains via the
    engine's fate_link_only request (pipeline -> bundle). Returns the
    linked session, or None on any failure (caller keeps the old one)."""
    if not isinstance(session, dict):
        return None
    try:
        body = infer({"questions": [], "fate_link_only": True,
                      "session": slim_session(session), "config": config})
    except Exception:  # noqa: BLE001 - linking is an optimization
        return None
    linked = body.get("session")
    return linked if isinstance(linked, dict) else None


def bundle_lines(lines: list[str], threshold: float = 0.85) -> list[str]:
    """Ingest bundling (incubation-project bundling discipline): lines
    whose token sets are near-identical (Jaccard >= threshold) form one
    bundle; only the first (strongest, caller-ordered) representative is
    kept. Used by targeted-ingest callers before append so near-duplicate
    template lines never grow the session."""
    kept: list[set] = []
    out: list[str] = []
    for line in lines:
        toks = set(line.lower().split())
        if any(toks and len(toks & k) / max(1, len(toks | k)) >= threshold
               for k in kept):
            continue
        kept.append(toks)
        out.append(line)
    return out


def keep_media_items(key: object, items: list[dict]) -> None:
    """Registry of co-ingested media items per session, in engine corpus
    order (only text-bearing items occupy a corpus line)."""
    if items:
        store().put_media(as_key(key), items)


def media_items(key: object) -> list[dict]:
    return store().media(as_key(key))


def session_for(key: object) -> dict | None:
    return store().session(as_key(key))


def drop_session(key: object) -> None:
    store().drop(as_key(key))


def keep_session(key: object, session: dict | None) -> None:
    if isinstance(session, dict):
        store().put_session(as_key(key), slim_session(session))


def keep_corpus(key: object, lines: list[str]) -> None:
    if lines:
        store().put_corpus(as_key(key), lines)


def corpus_line(key: object, idx: object) -> str | None:
    lines = corpus_lines(key)
    if isinstance(idx, int) and 0 <= idx < len(lines):
        return lines[idx]
    return None


def corpus_lines(key: object) -> list[str]:
    return store().corpus(as_key(key))


__all__ = ["SessionKey", "start", "stop", "infer", "chat_config", "slim_session",
           "link_session", "bundle_lines", "session_for", "keep_session",
           "drop_session", "keep_corpus", "corpus_line", "corpus_lines",
           "keep_media_items", "media_items", "session_lock", "store",
           "configure_store"]
