"""Structure-guided decode via the replaceable OpenAI-compatible decode head.

ValhallaBase owns the session, Fate routing and the FOG verdict; the attached
LM only turns retrieved evidence into a clean answer. It never sees the whole
corpus and it never overrides a Fate abstain.

This module is a thin compatibility wrapper around ``decode_head``. The
endpoint and model alias come from the shared attachment settings (see
``decode_head.settings``), not from a 24B-only special case. Talks to an
already-running llama.cpp (or compatible) server. If the head is unreachable,
callers fall back to the native Valhalla answer text.

A llama.cpp chat completion is not a native Fate hidden-state forward.
"""

from __future__ import annotations

from valhalla_server.decode_head import chat_completions, enabled, health, message_text, settings

SYSTEM = (
    "You are the decode head of a structure-memory system. Answer the question "
    "using ONLY the evidence lines provided. If the evidence does not contain "
    "the answer, say you don't know. One or two short sentences, no extra facts."
)


def __getattr__(name: str):
    # Call-time values so env/config changes apply without reimport.
    if name == "URL":
        return settings()["url"]
    if name == "MODEL":
        return settings()["model"]
    if name == "ENABLED":
        return enabled()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def available(timeout: float = 3.0) -> bool:
    return health(timeout=timeout)


def decode(question: str, evidence: list[str], timeout: float = 300.0) -> str | None:
    """Structure-guided decode: question + Valhalla-retrieved evidence only."""
    if not enabled() or not evidence:
        return None
    payload = {
        "model": settings()["model"],
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Evidence:\n" + "\n".join(evidence) +
                                        f"\n\nQuestion: {question}"},
        ],
        "temperature": 0.2,
        "max_tokens": 220,
    }
    try:
        body = chat_completions(payload, timeout=timeout)
        text = message_text(body).strip()
        return text or None
    except Exception:
        return None
