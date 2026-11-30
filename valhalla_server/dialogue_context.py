"""Passive dialogue topic context, kept separate from Fate answer winner.

This module watches chat turns, passively detects the topic currently being
discussed, and accumulates per-topic emphasis energy. Repeated emphasis turns a
literal topic into a core topic. Multi-topic state is held as signal groups;
the payload is injected into the bound-model answer context only. It never
enters Fate winner scoring, choice gates, or answer/label locking.
"""

from __future__ import annotations

from contextvars import ContextVar
from hashlib import sha256
import json
import os
import re
from typing import Any, Callable

DECAY = 0.72
CORE_THRESHOLD = 1.15
MAX_GROUPS = 8
MAX_ACTIVE = 3
RECENT_TURNS = 6

TOPIC_SYSTEM = (
    "You detect conversation topics. Identify the one to three short topic "
    "labels currently being discussed, using the recent turns and the current "
    "question. Use concise noun phrases. Do not answer the question and do not "
    "score document evidence. Return JSON only, with a list of labels and "
    "confidence values from 0 to 1."
)
TOPIC_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["label", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["topics"],
    "additionalProperties": False,
}

_STOPWORDS = frozenset({
    "according", "answer", "document", "explain", "give", "help", "only",
    "question", "reply", "tell", "what", "which", "why", "with", "without",
})

_current: ContextVar[dict[str, Any]] = ContextVar(
    "valhalla_dialogue_topic_context", default={},
)


def _store():
    from valhalla_server import internal
    return internal.store()


def _empty() -> dict[str, Any]:
    return {"turn": 0, "groups": {}, "recent": []}


def _load(key: object) -> dict[str, Any]:
    try:
        value = _store().dialogue_context(key)
    except Exception:
        return _empty()
    if not isinstance(value, dict):
        return _empty()
    groups: dict[str, dict[str, Any]] = {}
    raw_groups = value.get("groups")
    if isinstance(raw_groups, dict):
        for topic_id, group in raw_groups.items():
            if not isinstance(group, dict) or not isinstance(group.get("label"), str):
                continue
            try:
                energy = float(group.get("energy") or 0.0)
            except (TypeError, ValueError):
                energy = 0.0
            groups[str(topic_id)] = {
                "id": str(topic_id),
                "label": group["label"],
                "energy": max(0.0, energy),
                "hits": max(0, int(group.get("hits") or 0)),
                "last_turn": max(0, int(group.get("last_turn") or 0)),
            }
    recent = []
    raw_recent = value.get("recent")
    if isinstance(raw_recent, list):
        for row in raw_recent[-RECENT_TURNS:]:
            if isinstance(row, dict):
                recent.append({
                    "question": str(row.get("question") or "")[:800],
                    "answer": str(row.get("answer") or "")[:800],
                })
    try:
        turn = max(0, int(value.get("turn") or 0))
    except (TypeError, ValueError):
        turn = 0
    return {"turn": turn, "groups": groups, "recent": recent}


def _save(key: object, state: dict[str, Any]) -> None:
    try:
        _store().put_dialogue_context(key, state)
    except Exception:
        # Dialogue context is advisory: persistence failure must not break a turn.
        pass


def _topic_id(label: str) -> str:
    return "topic-" + sha256(label.strip().casefold().encode("utf-8")).hexdigest()[:10]


def _extract_json(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("topic detector returned no JSON object")
    value = json.loads(raw[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("topic detector returned a non-object")
    return value


def _lexical_topics(question: str) -> list[dict[str, Any]]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}|[\u4e00-\u9fff]{2,8}", question or "")
    unique: list[str] = []
    for token in tokens:
        if token.casefold() in _STOPWORDS or token.casefold() in {x.casefold() for x in unique}:
            continue
        unique.append(token)
    if not unique:
        return [{"label": "current-query", "confidence": 0.2}]
    return [{"label": token, "confidence": 0.3} for token in unique[:3]]


def detect_topics(question: str, recent: list[dict[str, Any]] | None = None,
                  *, complete: Callable[..., Any] | None = None) -> list[dict[str, Any]]:
    """Passively detect literal topics. Falls back to lexical detection."""
    from valhalla_server import model_binding

    call = complete or model_binding.complete
    record = {
        "recent": list(recent or [])[-RECENT_TURNS:],
        "question": str(question or "")[:2000],
    }
    messages = [
        {"role": "system", "content": TOPIC_SYSTEM},
        {"role": "user", "content": json.dumps(record, ensure_ascii=False)},
    ]
    try:
        result = call(
            messages,
            temperature=0.0,
            max_tokens=96,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "dialogue_topic_detect", "schema": TOPIC_SCHEMA},
            },
            timeout=float(os.environ.get("VALHALLA_DIALOGUE_TOPIC_TIMEOUT", "15")),
            retries=0,
        )
        payload = _extract_json(getattr(result, "text", ""))
        topics: list[dict[str, Any]] = []
        for row in payload.get("topics") or []:
            if not isinstance(row, dict):
                continue
            label = str(row.get("label") or "").strip()
            if not label:
                continue
            try:
                confidence = float(row.get("confidence") or 0.0)
            except (TypeError, ValueError):
                continue
            if confidence > 0:
                topics.append({"label": label[:80], "confidence": min(1.0, confidence)})
        return topics[:3] or _lexical_topics(question)
    except Exception:
        return _lexical_topics(question)


def _snapshot(state: dict[str, Any], literal: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    literal = list(literal or [])
    groups = sorted(
        state["groups"].values(),
        key=lambda group: (-group["energy"], group["id"]),
    )
    core = [group for group in groups if group["energy"] >= CORE_THRESHOLD][:MAX_ACTIVE]
    active: list[str] = []
    for item in literal + core:
        topic_id = item.get("id")
        if topic_id and topic_id not in active:
            active.append(topic_id)
    return {
        "turn": state["turn"],
        "literal": literal,
        "core": [
            {"id": group["id"], "label": group["label"],
             "energy": round(group["energy"], 4), "hits": group["hits"]}
            for group in core
        ],
        "active_topic_refs": active[:MAX_ACTIVE],
        "signal_groups": [
            {"id": group["id"], "label": group["label"],
             "energy": round(group["energy"], 4), "hits": group["hits"]}
            for group in groups[:MAX_GROUPS]
        ],
    }


def _apply(state: dict[str, Any], detected: list[dict[str, Any]],
           question: str, answer: str) -> list[dict[str, Any]]:
    turn = state["turn"] + 1
    literal: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in detected:
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        try:
            confidence = min(1.0, max(0.0, float(item.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            continue
        topic_id = _topic_id(label)
        group = state["groups"].setdefault(topic_id, {
            "id": topic_id, "label": label, "energy": 0.0, "hits": 0, "last_turn": 0,
        })
        group["label"] = label
        group["energy"] = min(6.0, group["energy"] * DECAY + confidence)
        group["hits"] += 1
        group["last_turn"] = turn
        seen.add(topic_id)
        literal.append({"id": topic_id, "label": label, "confidence": round(confidence, 4)})
    for topic_id, group in state["groups"].items():
        if topic_id not in seen:
            group["energy"] *= DECAY
    state["groups"] = dict(sorted(
        state["groups"].items(),
        key=lambda pair: (-pair[1]["energy"], pair[0]),
    )[:MAX_GROUPS])
    state["turn"] = turn
    state["recent"].append({
        "question": str(question or "")[:800],
        "answer": str(answer or "")[:800],
    })
    state["recent"] = state["recent"][-RECENT_TURNS:]
    return literal


def begin_turn(key: object, question: str, *,
               complete: Callable[..., Any] | None = None) -> tuple[Any, list[dict[str, Any]]]:
    """Set the advisory topic context for this turn; call finish_turn in finally."""
    state = _load(key)
    detected = detect_topics(question, state["recent"], complete=complete)
    token = _current.set(_snapshot(state, [
        {"id": _topic_id(item["label"]), **item} for item in detected
    ]))
    return token, detected


def finish_turn(token: Any, key: object, question: str, answer: str,
                detected: list[dict[str, Any]]) -> dict[str, Any]:
    state = _load(key)
    literal = _apply(state, detected, question, answer)
    payload = _snapshot(state, literal)
    _save(key, state)
    try:
        _current.reset(token)
    except (ValueError, RuntimeError):
        pass
    return payload


def current_payload() -> dict[str, Any]:
    """Topic context for the answer LLM. Never touches winner/gate logic."""
    value = _current.get()
    return dict(value) if isinstance(value, dict) else {}


def snapshot(key: object) -> dict[str, Any]:
    """Read the persisted dialogue topic state without changing it."""
    return _snapshot(_load(key))
