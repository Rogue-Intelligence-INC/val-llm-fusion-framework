"""Central boolean feature flags for the Fate architecture.

Natural structure-field constraints are the default main mode. Callers may
still opt out explicitly with ``0`` / ``false`` / ``no`` / ``off``; an unset or
empty variable keeps the architecture default.
"""
from __future__ import annotations

import os

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def enabled(name: str, *, default: bool = True) -> bool:
    """Resolve a boolean env flag, preserving the architectural default."""
    raw = os.environ.get(name, "").strip().casefold()
    if not raw:
        return default
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    return default
