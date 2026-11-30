"""Bounded text budget for bound-model judge prompts.

The official Fate field may ingest a whole long-context line, but a bound
judge cannot: longbench/RULER lines have produced 155k-token JSON requests
against a 32k context. This module is deliberately output-side plumbing only.
It caps text before the bound-model call without changing field assignment,
winner selection, labels, or the NIAH abstain gate.
"""
from __future__ import annotations

import os

# Judge prompts are independent of probe packing (VALHALLA_TEST_PROMPT_TOKEN_BUDGET).
# 18k tokens leaves schema/system/JSON overhead below a 32k context while still
# giving ~1900 chars per line for a 24-line signal feed.
JUDGE_TOKEN_BUDGET = 18000
_budget_env = os.environ.get("VALHALLA_JUDGE_TOKEN_BUDGET", "").strip()
if _budget_env.isdigit() and int(_budget_env) > 0:
    JUDGE_TOKEN_BUDGET = int(_budget_env)

# Conservative for mixed prose, code and numeric IDs.
CHARS_PER_TOKEN = 3
MIN_ITEM_CHARS = 512
OMISSION_MARKER = "\n...[middle omitted]...\n"


def total_chars() -> int:
    return JUDGE_TOKEN_BUDGET * CHARS_PER_TOKEN


def item_chars(count: int, *, reserved_chars: int = 0) -> int:
    """Per-item character cap after reserving space for headers/schema."""
    available = total_chars() - max(0, int(reserved_chars))
    share = available // max(1, int(count))
    return max(MIN_ITEM_CHARS, share)


def safe_text(raw, char_limit: int | None = None) -> str:
    """Keep the head and tail of long text; never alter short text."""
    text = raw if isinstance(raw, str) else str(raw or "")
    limit = int(char_limit if char_limit is not None else total_chars())
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker_len = len(OMISSION_MARKER)
    if limit <= marker_len:
        return text[:limit]
    head = (limit - marker_len) // 2
    tail = limit - marker_len - head
    return text[:head] + OMISSION_MARKER + text[-tail:]
