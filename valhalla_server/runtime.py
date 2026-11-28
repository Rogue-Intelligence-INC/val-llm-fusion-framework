"""Valhalla engines at rest are VALENC1. They are decrypted only inside this project.

provision() copies each built engine from the Valhalla checkout into
runtime/<name>.enc. engine() decrypts one into a unique temp file under
runtime/.cache for this process.

Plaintext hygiene (decrypted copies must never accumulate):
- every decrypted file carries the owning PID in its name
  (``<stem>_<pid>_<rand>.exe``) or, for model folders, an ``.owner`` file;
- purge_stale_cache() runs at server start and removes every plaintext
  artifact whose owner process is gone (hard kills / crashes included);
- cleanup() runs at normal exit (atexit) and on SIGINT/SIGTERM/SIGBREAK,
  after shutdown hooks (e.g. stopping the engine subprocess, which on
  Windows keeps its exe locked) have run.
A hard kill (taskkill /F, power loss) cannot run cleanup; the next start
purges what was left behind.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

from valhalla_server import config
from valhalla_server.config import ENGINES, RUNTIME_ENC, VALHALLA_HOME
from valhalla_server.valenc import decrypt_file, encrypt_file, load_key

_lock = threading.Lock()
_live: dict[str, Path] = {}
_owned_dirs: set[Path] = set()
_hooks: list = []
_installed = False
_signals_installed = False

OWNER_FILE = ".owner"
_PID_RE = re.compile(r"^(?P<stem>.+?)_(?P<pid>\d+)_[a-zA-Z0-9_-]+\.exe$")


def _cache() -> Path:
    # Read through the module so tests (and VALHALLA_CACHE) can redirect it.
    return Path(config.CACHE)


def protected_cache_paths() -> list[Path]:
    """Product caches that must never be purged by serve() or the demo."""
    root = Path(config.ROOT)
    return [
        root / "runtime" / ".cache",
        root / "output" / "eval-boost-p0p1-20261126" / "isolated-cache",
        root / "output" / "local-official-fate-20261126" / "isolated-cache",
    ]


def cache_purge_blocked(path: Path) -> str | None:
    """Why a cache must not be purged, or None if purge of this path is allowed."""
    try:
        resolved = Path(path).resolve()
    except OSError:
        return None
    for protected in protected_cache_paths():
        try:
            if resolved == protected.resolve():
                return "protected_product_cache"
        except OSError:
            continue
    return None


def _source(name: str) -> Path:
    path = VALHALLA_HOME / "target" / "release" / name
    if not path.is_file():
        raise FileNotFoundError(f"找不到引擎 {name}，先在 Valhalla 仓库构建它。")
    return path


def provision() -> list[dict]:
    RUNTIME_ENC.mkdir(parents=True, exist_ok=True)
    key = load_key()
    out = []
    for name in ENGINES:
        src = _source(name)
        dest = RUNTIME_ENC / f"{name}.enc"
        if not dest.is_file() or dest.stat().st_mtime < src.stat().st_mtime:
            encrypt_file(src, dest, key)
        out.append({"engine": name, "format": "valenc1", "bytes": dest.stat().st_size})
    return out


# -- process liveness ------------------------------------------------------

def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _unlink(path: Path, retries: int = 10) -> bool:
    for i in range(retries):
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError:
            # Windows: an exe stays locked for a moment after its process exits.
            time.sleep(0.2 * (i + 1))
    return False


def _owner_of_dir(folder: Path) -> int | None:
    try:
        return int((folder / OWNER_FILE).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def purge_stale_cache(cache: Path | None = None) -> dict:
    """Remove decrypted leftovers whose owning process is gone.

    - ``*.exe`` named ``<stem>_<pid>_<rand>.exe``: removed unless <pid> is alive;
      any other ``*.exe`` in the cache is removed unconditionally.
    - model folders: removed unless their ``.owner`` PID is alive
      (folders without an owner file predate this scheme and are removed).
    Returns counts and bytes for logging."""
    root = Path(cache) if cache is not None else _cache()
    report = {"files": 0, "dirs": 0, "bytes": 0, "kept": 0, "failed": [], "skipped": False, "reason": None}
    blocked = cache_purge_blocked(root)
    if blocked:
        report["skipped"] = True
        report["reason"] = blocked
        return report
    if not root.is_dir():
        return report
    for item in root.iterdir():
        try:
            if item.is_file():
                m = _PID_RE.match(item.name)
                if m and pid_alive(int(m.group("pid"))):
                    report["kept"] += 1
                    continue
                size = item.stat().st_size
                if _unlink(item, retries=3):
                    report["files"] += 1
                    report["bytes"] += size
                else:
                    report["failed"].append(str(item))
            elif item.is_dir():
                owner = _owner_of_dir(item)
                if owner is not None and pid_alive(owner):
                    report["kept"] += 1
                    continue
                size = sum(p.stat().st_size for p in item.rglob("*") if p.is_file())
                shutil.rmtree(item, ignore_errors=True)
                if item.exists():
                    report["failed"].append(str(item))
                else:
                    report["dirs"] += 1
                    report["bytes"] += size
        except OSError as exc:
            report["failed"].append(f"{item}: {exc}")
    return report


# -- shutdown --------------------------------------------------------------

def on_shutdown(fn) -> None:
    """Register a hook that must run BEFORE plaintext cleanup (e.g. stop the
    engine subprocess so its exe is no longer locked)."""
    with _lock:
        if fn not in _hooks:
            _hooks.append(fn)
    _install_atexit()


def own_dir(folder: Path) -> None:
    """Mark a decrypted model folder as owned by this process; it is removed
    by cleanup() and, if this process dies, by the next purge."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / OWNER_FILE).write_text(str(os.getpid()), encoding="utf-8")
    with _lock:
        _owned_dirs.add(folder)
    _install_atexit()


def cleanup() -> None:
    for fn in list(reversed(_hooks)):
        try:
            fn()
        except Exception:  # noqa: BLE001 - cleanup must keep going
            pass
    with _lock:
        for path in list(_live.values()):
            _unlink(path)
        _live.clear()
        for folder in list(_owned_dirs):
            shutil.rmtree(folder, ignore_errors=True)
        _owned_dirs.clear()


def _install_atexit() -> None:
    global _installed
    if not _installed:
        atexit.register(cleanup)
        _installed = True


def install_signal_handlers() -> None:
    """Turn SIGTERM / SIGBREAK into a normal exit so atexit cleanup runs
    (SIGINT already raises KeyboardInterrupt). Main thread only."""
    global _signals_installed
    if _signals_installed or threading.current_thread() is not threading.main_thread():
        return

    def _exit(signum, _frame):
        raise SystemExit(128 + int(signum))

    for name in ("SIGTERM", "SIGBREAK", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, _exit)
            except (OSError, ValueError):
                pass
    _signals_installed = True
    _install_atexit()


def engine(name: str) -> Path:
    with _lock:
        if name in _live and _live[name].is_file():
            return _live[name]
        enc = RUNTIME_ENC / f"{name}.enc"
        # Re-provision when the built engine is newer than the encrypted
        # copy; otherwise engine updates silently never take effect.
        try:
            src = _source(name)
        except FileNotFoundError:
            src = None
        if not enc.is_file() or (src is not None and enc.stat().st_mtime < src.stat().st_mtime):
            provision()
        if not enc.is_file():
            raise FileNotFoundError(f"引擎没有加密副本：{name}")
        cache = _cache()
        cache.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f"{Path(name).stem}_{os.getpid()}_", suffix=".exe", dir=cache)
        os.close(fd)
        dest = Path(tmp)
        try:
            decrypt_file(enc, dest, load_key())
            with dest.open("rb") as fh:
                if fh.read(2) != b"MZ":
                    raise RuntimeError(f"解密后的引擎不是可执行文件：{name}")
        except BaseException:
            _unlink(dest, retries=3)
            raise
        _live[name] = dest
    _install_atexit()
    return dest


def status() -> dict:
    rows = []
    for name in ENGINES:
        enc = RUNTIME_ENC / f"{name}.enc"
        rows.append({"engine": name, "encrypted": enc.is_file(), "bytes": enc.stat().st_size if enc.is_file() else 0})
    return {"format": "valenc1", "engines": rows}


if __name__ == "__main__":  # pragma: no cover - manual purge
    print(purge_stale_cache(), file=sys.stderr)
