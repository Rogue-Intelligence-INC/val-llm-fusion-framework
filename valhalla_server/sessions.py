"""Persistent Fate sessions, isolated per tenant.

A session is addressed by ``SessionKey(tenant, session_id, model)``: the
tenant comes from the API key, the session id from the request
(``X-Session-Id`` header or ``session_id`` body field, default
``"default"``), the model from the request. Two tenants can never read or
overwrite each other's session even with identical session ids.

State per key (all JSON): the slimmed engine session, the ingested corpus
lines, and the co-ingested media registry. Stored in one sqlite file
(stdlib sqlite3, WAL) so sessions survive a restart. One connection is
shared behind an RLock; ``lock_for(key)`` hands out a per-session lock so
a read-modify-write chat turn on one session is serialized while other
sessions proceed in parallel.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
DEFAULT_SESSION = "default"
DEFAULT_TENANT = "default"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    tenant TEXT NOT NULL, session_id TEXT NOT NULL, model TEXT NOT NULL,
    session TEXT, corpus TEXT, media TEXT, signal_index TEXT, dialogue_context TEXT,
    created REAL NOT NULL, updated REAL NOT NULL,
    PRIMARY KEY (tenant, session_id, model));
CREATE INDEX IF NOT EXISTS sessions_tenant ON sessions(tenant, updated);
"""


class SessionKey(NamedTuple):
    tenant: str
    session_id: str
    model: str


def valid_session_id(value: object) -> bool:
    return isinstance(value, str) and bool(SESSION_ID_RE.match(value))


def as_key(key: object) -> SessionKey:
    """Accept a SessionKey/tuple, or a bare model id (legacy callers ->
    tenant/session "default")."""
    if isinstance(key, SessionKey):
        return key
    if isinstance(key, tuple) and len(key) == 3:
        return SessionKey(*(str(x) for x in key))
    return SessionKey(DEFAULT_TENANT, DEFAULT_SESSION, str(key))


class SessionStore:
    def __init__(self, db_path: Path | str):
        self.path = Path(db_path)
        if str(db_path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        with self._lock:
            if str(db_path) != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(_SCHEMA)
            columns = {row[1] for row in self._db.execute("PRAGMA table_info(sessions)")}
            if "signal_index" not in columns:
                self._db.execute("ALTER TABLE sessions ADD COLUMN signal_index TEXT")
            if "dialogue_context" not in columns:
                self._db.execute("ALTER TABLE sessions ADD COLUMN dialogue_context TEXT")
        self._key_locks: dict[SessionKey, threading.RLock] = {}
        self._key_locks_guard = threading.Lock()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def lock_for(self, key: object) -> threading.RLock:
        k = as_key(key)
        with self._key_locks_guard:
            lock = self._key_locks.get(k)
            if lock is None:
                lock = self._key_locks[k] = threading.RLock()
            return lock

    def _get(self, key: object, column: str):
        k = as_key(key)
        with self._lock:
            row = self._db.execute(
                f"SELECT {column} FROM sessions WHERE tenant=? AND session_id=? AND model=?",
                (k.tenant, k.session_id, k.model)).fetchone()
        if not row or row[0] is None:
            return None
        return json.loads(row[0])

    def _put(self, key: object, column: str, value) -> None:
        k = as_key(key)
        now = time.time()
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._db.execute(
                f"INSERT INTO sessions(tenant, session_id, model, {column}, created, updated) "
                f"VALUES (?,?,?,?,?,?) ON CONFLICT(tenant, session_id, model) "
                f"DO UPDATE SET {column}=excluded.{column}, updated=excluded.updated",
                (k.tenant, k.session_id, k.model, raw, now, now))

    def session(self, key: object) -> dict | None:
        value = self._get(key, "session")
        return value if isinstance(value, dict) else None

    def put_session(self, key: object, session: dict) -> None:
        self._put(key, "session", session)

    def corpus(self, key: object) -> list[str]:
        value = self._get(key, "corpus")
        return list(value) if isinstance(value, list) else []

    def put_corpus(self, key: object, lines: list[str]) -> None:
        self._put(key, "corpus", list(lines))

    def media(self, key: object) -> list[dict]:
        value = self._get(key, "media")
        return list(value) if isinstance(value, list) else []

    def put_media(self, key: object, items: list[dict]) -> None:
        self._put(key, "media", list(items))

    def signal_index(self, key: object) -> dict | None:
        """Corpus-bound Fate signal sidecar (dynamic paging only)."""
        value = self._get(key, "signal_index")
        return value if isinstance(value, dict) else None

    def put_signal_index(self, key: object, index: dict) -> None:
        self._put(key, "signal_index", index)

    def dialogue_context(self, key: object) -> dict | None:
        """Passive dialogue topic state (separate from Fate answer winner)."""
        value = self._get(key, "dialogue_context")
        return value if isinstance(value, dict) else None

    def put_dialogue_context(self, key: object, state: dict) -> None:
        self._put(key, "dialogue_context", state)

    def put_document(self, key: SessionKey, session: dict, document: dict) -> None:
        """Commit an engine session and its source metadata in one SQLite write."""
        self._put(key, "session", {"engine": session, "document": document, "activation_id": uuid4().hex})

    def put_feedback(self, key: SessionKey, workspace: dict, feedback: dict) -> bool:
        """Checkpoint only against the exact workspace used for this answer."""
        before = json.dumps(workspace, ensure_ascii=False, separators=(",", ":"))
        after = json.dumps({**workspace, "feedback": feedback}, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            result = self._db.execute(
                "UPDATE sessions SET session=?, updated=? WHERE tenant=? AND session_id=? AND model=? AND session=?",
                (after, time.time(), *key, before))
            return result.rowcount == 1

    def drop(self, key: object, *, media: bool = False) -> None:
        """Forget the engine session and corpus (the media registry is kept
        unless media=True, matching the previous in-memory behavior)."""
        k = as_key(key)
        with self._lock:
            if media:
                self._db.execute("DELETE FROM sessions WHERE tenant=? AND session_id=? AND model=?",
                                 (k.tenant, k.session_id, k.model))
            else:
                self._db.execute("UPDATE sessions SET session=NULL, corpus=NULL, signal_index=NULL, "
                                 "dialogue_context=NULL, updated=? "
                                 "WHERE tenant=? AND session_id=? AND model=?",
                                 (time.time(), k.tenant, k.session_id, k.model))

    def list(self, tenant: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT session_id, model, created, updated, session IS NOT NULL, "
                "length(session) FROM sessions WHERE tenant=? ORDER BY updated DESC",
                (tenant,)).fetchall()
        return [{"session_id": r[0], "model": r[1], "created": r[2], "updated": r[3],
                 "has_session": bool(r[4]), "bytes": r[5] or 0} for r in rows]

    def delete_tenant_session(self, tenant: str, session_id: str) -> int:
        with self._lock:
            cur = self._db.execute("DELETE FROM sessions WHERE tenant=? AND session_id=?",
                                   (tenant, session_id))
            return cur.rowcount
