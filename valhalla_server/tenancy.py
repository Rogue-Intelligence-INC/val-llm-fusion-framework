"""API keys -> tenants, per-key quotas and usage, token-bucket rate limit.

Adapted from val-video-boost's fate_store/fate_keys design (copied, not
imported): keys are stored only as sha256 hashes in one sqlite file
(stdlib, WAL, one connection behind an RLock); the plaintext key is shown
once by ``add``.

  keys   key_hash, tenant, label, active, quota_requests, quota_tokens
         (NULL = unlimited), rate_per_min, burst (NULL = server default)
  usage  key_hash -> requests, tokens

Auth modes (resolved per request):
  * tenant key (``Authorization: Bearer <key>`` or ``X-API-Key``) found in
    the DB -> that key's tenant; quota + rate limit apply; not admin.
  * ``VALHALLA_SERVER_KEY`` (legacy single key) -> tenant "default", admin,
    no quota / rate limit. Accepted whether or not tenant keys exist.
  * no active tenant keys and no legacy key -> open mode: tenant
    "default", admin (local development only).
  * otherwise -> 401.
Token counts are estimates (ceil(chars/4)); no tokenizer is loaded.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
DEFAULT_TENANT = "default"
ANON = "anonymous"      # usage bucket in open mode
LEGACY = "legacy-env"   # usage bucket for VALHALLA_SERVER_KEY
KEY_PREFIX = "vls_"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS keys (
    key_hash TEXT PRIMARY KEY, tenant TEXT NOT NULL, label TEXT DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1,
    quota_requests INTEGER, quota_tokens INTEGER,
    rate_per_min REAL, burst INTEGER,
    created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS keys_tenant ON keys(tenant);
CREATE TABLE IF NOT EXISTS usage (
    key_hash TEXT PRIMARY KEY, requests INTEGER NOT NULL DEFAULT 0,
    tokens INTEGER NOT NULL DEFAULT 0, updated REAL);
"""


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def valid_tenant(tenant: object) -> bool:
    return isinstance(tenant, str) and bool(TENANT_RE.match(tenant))


def estimate_tokens(text: str) -> int:
    return int(math.ceil(len(text or "") / 4.0))


class KeyStore:
    def __init__(self, db_path: Path | str):
        self.path = Path(db_path)
        if str(db_path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            if str(db_path) != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _q(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # -- keys -------------------------------------------------------------
    def add_key(self, tenant: str, label: str = "", quota_requests: int | None = None,
                quota_tokens: int | None = None, rate_per_min: float | None = None,
                burst: int | None = None, key: str | None = None) -> str:
        if not valid_tenant(tenant):
            raise ValueError(f"invalid tenant id {tenant!r} (lowercase a-z0-9_-, max 64)")
        key = key or (KEY_PREFIX + secrets.token_urlsafe(24))
        self._q("INSERT INTO keys(key_hash, tenant, label, active, quota_requests, quota_tokens, "
                "rate_per_min, burst, created) VALUES (?,?,?,?,?,?,?,?,?)",
                (hash_key(key), tenant, label, 1, quota_requests, quota_tokens,
                 rate_per_min, burst, time.time()))
        return key

    def _one(self, prefix: str) -> str | int:
        if not prefix or len(prefix) < 6:
            return 0
        rows = self._q("SELECT key_hash FROM keys WHERE key_hash LIKE ?", (prefix + "%",))
        if len(rows) != 1:
            return -len(rows) if rows else 0
        return rows[0]["key_hash"]

    def revoke(self, prefix: str) -> int:
        kh = self._one(prefix)
        if not isinstance(kh, str):
            return kh
        self._q("UPDATE keys SET active=0 WHERE key_hash=?", (kh,))
        return 1

    def set_limits(self, prefix: str, **fields) -> int:
        allowed = {"quota_requests", "quota_tokens", "rate_per_min", "burst"}
        kh = self._one(prefix)
        if not isinstance(kh, str):
            return kh
        for name, value in fields.items():
            if name not in allowed:
                raise ValueError(name)
            self._q(f"UPDATE keys SET {name}=? WHERE key_hash=?", (value, kh))
        return 1

    def lookup(self, key: str) -> dict | None:
        rows = self._q("SELECT * FROM keys WHERE key_hash=? AND active=1", (hash_key(key),))
        return dict(rows[0]) if rows else None

    def get(self, key_hash: str) -> dict | None:
        rows = self._q("SELECT * FROM keys WHERE key_hash=?", (key_hash,))
        return dict(rows[0]) if rows else None

    def has_active_keys(self) -> bool:
        return bool(self._q("SELECT 1 FROM keys WHERE active=1 LIMIT 1"))

    def list_keys(self) -> list[dict]:
        rows = self._q("SELECT k.*, u.requests, u.tokens FROM keys k "
                       "LEFT JOIN usage u ON u.key_hash = k.key_hash ORDER BY k.created")
        return [dict(r) for r in rows]

    # -- usage ------------------------------------------------------------
    def usage(self, key_hash: str) -> dict:
        rows = self._q("SELECT requests, tokens FROM usage WHERE key_hash=?", (key_hash,))
        return dict(rows[0]) if rows else {"requests": 0, "tokens": 0}

    def add_usage(self, key_hash: str, requests: int = 0, tokens: int = 0) -> None:
        self._q("INSERT INTO usage(key_hash, requests, tokens, updated) VALUES (?,?,?,?) "
                "ON CONFLICT(key_hash) DO UPDATE SET requests=requests+excluded.requests, "
                "tokens=tokens+excluded.tokens, updated=excluded.updated",
                (key_hash, int(requests), int(tokens), time.time()))

    def quota_exceeded(self, key_hash: str) -> str | None:
        """Return 'requests' / 'tokens' when that quota is used up, else None."""
        row = self.get(key_hash)
        if not row:
            return None
        used = self.usage(key_hash)
        if row["quota_requests"] is not None and used["requests"] >= row["quota_requests"]:
            return "requests"
        if row["quota_tokens"] is not None and used["tokens"] >= row["quota_tokens"]:
            return "tokens"
        return None


class RateLimiter:
    """In-memory token bucket per key_hash (resets on restart by design)."""

    def __init__(self, default_per_min: float = 60.0, default_burst: int = 10, clock=time.monotonic):
        self.default_per_min = float(default_per_min)
        self.default_burst = int(default_burst)
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key_hash: str, per_min: float | None = None, burst: int | None = None) -> tuple[bool, float]:
        """Take one token. Returns (allowed, retry_after_seconds)."""
        rate = (per_min if per_min is not None else self.default_per_min) / 60.0
        cap = float(burst if burst is not None else self.default_burst)
        if rate <= 0 or cap <= 0:
            return True, 0.0  # 0 / negative disables limiting for this key
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key_hash, (cap, now))
            tokens = min(cap, tokens + (now - last) * rate)
            if tokens >= 1.0:
                self._buckets[key_hash] = (tokens - 1.0, now)
                return True, 0.0
            self._buckets[key_hash] = (tokens, now)
            return False, (1.0 - tokens) / rate


@dataclass(frozen=True)
class Principal:
    tenant: str
    key_hash: str
    admin: bool
    mode: str  # "tenant" | "legacy" | "open"
    rate_per_min: float | None = None
    burst: int | None = None


class AuthError(Exception):
    def __init__(self, status: int, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after


def presented_key(headers) -> str:
    auth = (headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return (headers.get("X-API-Key") or "").strip()


class Gate:
    """Authentication + quota + rate limit for one server."""

    def __init__(self, keys: KeyStore, legacy_key: str = "", limiter: RateLimiter | None = None):
        self.keys = keys
        self.legacy_key = legacy_key or ""
        self.limiter = limiter or RateLimiter()

    def authenticate(self, headers) -> Principal:
        key = presented_key(headers)
        if key:
            if self.legacy_key and hmac.compare_digest(key, self.legacy_key):
                return Principal(DEFAULT_TENANT, LEGACY, True, "legacy")
            row = self.keys.lookup(key)
            if row:
                return Principal(row["tenant"], row["key_hash"], False, "tenant",
                                 row.get("rate_per_min"), row.get("burst"))
            raise AuthError(401, "API Key 不对。")
        if not self.legacy_key and not self.keys.has_active_keys():
            return Principal(DEFAULT_TENANT, ANON, True, "open")
        raise AuthError(401, "缺少 API Key（Authorization: Bearer <key> 或 X-API-Key）。")

    def admit(self, principal: Principal) -> None:
        """Quota then rate limit; raises AuthError(429). Tenant keys only."""
        if principal.mode != "tenant":
            return
        which = self.keys.quota_exceeded(principal.key_hash)
        if which:
            raise AuthError(429, f"额度已用完（{which}）。")
        ok, retry = self.limiter.allow(principal.key_hash, principal.rate_per_min, principal.burst)
        if not ok:
            raise AuthError(429, "请求太频繁，请稍后再试。", retry_after=max(retry, 0.001))

    def charge(self, principal: Principal) -> None:
        """Count one billable request (POST) for the principal's usage bucket."""
        self.keys.add_usage(principal.key_hash, requests=1)

    def add_tokens(self, principal: Principal, tokens: int) -> None:
        if tokens > 0:
            self.keys.add_usage(principal.key_hash, tokens=int(tokens))
