"""Shared helpers for the stdlib unit tests (no engine, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeEngine:
    """Stands in for ValhallaBase /v1/infer. Session = corpus it has seen."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, payload: dict) -> dict:
        self.calls.append(payload)
        prev = payload.get("session") or {}
        corpus = list(prev.get("corpus") or []) + list(payload.get("context") or [])
        corpus += [i.get("text") for i in payload.get("append_items") or payload.get("context_items") or []
                   if i.get("text")]
        session = {"corpus": corpus, "snapshot": {"fragments": []}, "turns": int(prev.get("turns", 0)) + 1}
        if payload.get("fate_link_only"):
            return {"session": session}
        q = (payload.get("questions") or [{}])
        question = q[0].get("text", "") if q else ""
        return {"rows": [{"answer": f"engine answer for: {question} (seen {len(corpus)} lines)",
                          "decode_path": "native", "fog_decision": {"decision": "emit"},
                          "retrieval_corpus_idx": None}],
                "session": session}
