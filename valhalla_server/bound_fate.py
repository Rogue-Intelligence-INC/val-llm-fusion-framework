"""Fate probes driven by the one official bound model.

Fate is a Boost component, not a second model. Official incubate / probe /
verify signals are produced by calling ``model_binding.complete`` (and an
optional tokenizer helper) on the bound LM. This is not ValhallaBase
hidden-state forward, and it does not materialize or start a baked 0.5B
checkpoint.

The Python Fate scheduler (``fate_coverage.verify``, contrast / reverse
probes, ``require_complete_verification``, ``release_corrected``) is
unchanged. Only the probe backend changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from typing import Any

from valhalla_server import model_binding
from valhalla_server.model_binding import complete as bound_complete, current as bound_model, status

# Official bound-model relative margin used as fate_grasp.alg_delta_rel so the
# existing Fate bidirectional gate can run. This is a published official
# constant (same 0.01 figure historically observed as engine eq_thr), not
# native hidden-state algebra computed inside ValhallaBase.
MARGIN_FLOOR = 0.01

# Product-default packing budget assumes a 2048-token bound model and is
# not changed here. Probe prompts are packed in batches under this budget,
# leaving room for the score JSON. Test-only process overrides:
# VALHALLA_TEST_PROMPT_TOKEN_BUDGET and VALHALLA_TEST_MAX_LINES_PER_BATCH.
PROMPT_TOKEN_BUDGET = 1500
COMPLETION_TOKENS = 384
MAX_LINES_PER_BATCH = 12
_budget_env = os.environ.get("VALHALLA_TEST_PROMPT_TOKEN_BUDGET", "").strip()
if _budget_env.isdigit() and int(_budget_env) > 0:
    PROMPT_TOKEN_BUDGET = int(_budget_env)
_batch_env = os.environ.get("VALHALLA_TEST_MAX_LINES_PER_BATCH", "").strip()
if _batch_env.isdigit() and int(_batch_env) > 0:
    MAX_LINES_PER_BATCH = int(_batch_env)

PROBE_POLICY = "fate_bound_probe"
PROBE_SYSTEM = (
    "You are the Fate probe scorer for official Boost. "
    "Score the association between the QUERY and each ITEM. "
    "The query may be a question or an evidence statement; items may be "
    "evidence lines or short question or control phrases. "
    "Return only JSON with scores keyed by item id. Include every required id. "
    "Use score 0 when there is no relation; never omit an item. "
    "Use a 0-10 scale. Give 10 only when the item specifically supports the "
    "exact entity and the exact attribute in the query (or, if the query is a "
    "statement, the item asks about or names that same fact). "
    "If one record explicitly supersedes another for the same entity and "
    "attribute, the superseding or later record must score strictly higher "
    "than the superseded record. Never give those two records the same score. "
    "If two records have the same authority and the same effective date, and "
    "neither explicitly supersedes the other, they must receive the same "
    "score. List order is not precedence; do not invent a winner. "
    "Give a mid score (3-7) for genuine partial support: the same entity with a "
    "different or outdated value, the same attribute without the exact entity, "
    "or a shortened or generic form of the same question or attribute. "
    "Use 0 for other entities, unrelated attributes, and incidental shared "
    "words. Use only the supplied items. Do not write an answer."
)
REVERSE_SYSTEM = (
    "You are the Fate reverse probe scorer for official Boost. "
    "The QUERY is an evidence statement. Each ITEM is a question or a short "
    "control phrase. Score how specifically each item is asking about the fact "
    "in the QUERY. Return only JSON with scores keyed by every required item id. "
    "Use zero for unrelated items. Use a 0-10 scale. "
    "The full question that names the same entity and attribute as the evidence "
    "should score highest (near 10). A shortened or generic form of that same "
    "question, or a control phrase taken from the same entity or attribute, "
    "must receive a mid score (3-7), not 0; it is still about the same topic "
    "but is less specific. Unrelated items score 0. Do not write an answer."
)
PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "score": {"type": "number"},
                },
                "required": ["id", "score"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["scores"],
    "additionalProperties": False,
}

_LOCK = threading.Lock()
_CALLS: list[dict[str, Any]] = []


class WindowLimitError(RuntimeError):
    """A bound-model Fate prompt exceeded the attached model's context window."""


def drain_calls() -> list[dict[str, Any]]:
    with _LOCK:
        items = list(_CALLS)
        _CALLS.clear()
        return items


def peek_calls() -> list[dict[str, Any]]:
    with _LOCK:
        return list(_CALLS)


def _record(entry: dict[str, Any]) -> None:
    with _LOCK:
        _CALLS.append(entry)


def _is_window_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "http 400" in text or "context-window" in text or "n_ctx" in text or "context size" in text


def incubate(lines) -> dict[str, Any]:
    """Build a Fate workspace from the document lines. No engine, no second model."""
    bound_model()
    return {
        "corpus": list(lines),
        "probe_backend": "bound_model",
        "model_binding": status(),
    }


def _extract_json(text: str) -> Any:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        blob = raw[start:end + 1]
    else:
        blob = raw
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", blob)
        return json.loads(cleaned)


def _schema_for(ids) -> dict:
    ids = range(ids) if isinstance(ids, int) else ids
    keys = [str(index) for index in ids]
    # Source addresses are required properties, not an array length that can
    # still repeat one id and omit another during constrained generation.
    return {"type": "object", "properties": {"scores": {
        "type": "object", "properties": {key: {"type": "number", "minimum": 0, "maximum": 10} for key in keys},
        "required": keys, "additionalProperties": False}}, "required": ["scores"], "additionalProperties": False}


def _payload(question: str, batch: list[tuple[int, str]], *, retry: bool = False, tie_break: bool = False) -> dict:
    ids = [index for index, _ in batch]
    record = {
        "query": question,
        "question": question,
        "ids_required": ids,
        "lines": [{"id": index, "text": line} for index, line in batch],
    }
    if tie_break:
        record["instruction"] = (
            "These items previously received the same score. Score them again. "
            "If one explicitly supersedes the other, or is a later current record "
            "that supersedes the earlier one, it must score strictly higher. "
            "If they have the same authority and effective date and neither "
            "explicitly supersedes the other, keep the same score; they are "
            "genuinely equivalent unresolved conflicts. List order is not "
            "precedence. Do not invent a winner."
        )
    elif retry:
        record["instruction"] = (
            "The previous response omitted ids or returned an empty scores array. "
            "Return one numeric score for every id in ids_required. Use 0 when "
            "there is no relation. Do not omit ids."
        )
    return record


def parse_score_payload(text: str, allowed: set[int]) -> tuple[dict[int, float], set[int]]:
    """Return (positive scores, missing ids). Zeros count as present but not positive."""
    payload = _extract_json(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("scores"), (list, dict)):
        raise ValueError("Fate probe returned no score map")
    rows = payload["scores"]
    if isinstance(rows, dict):
        rows = [{"id": int(key), "score": value} for key, value in rows.items() if str(key).isdigit()]
    present: dict[int, float] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        index = item.get("id")
        score = item.get("score")
        if type(index) is not int or index not in allowed:
            continue
        try:
            value = float(score)
        except (TypeError, ValueError):
            continue
        if value != value or value == float("inf") or value == float("-inf"):  # NaN/Inf
            continue
        present[index] = value
    missing = set(allowed) - set(present)
    positives = {index: value for index, value in present.items() if value > 0}
    # Keep the highest positive if an id appears twice.
    out: dict[int, float] = {}
    for index, value in positives.items():
        out[index] = max(value, out.get(index, 0.0))
    return out, missing


def _parse_scores(text: str, allowed: set[int]) -> dict[int, float]:
    scores, _missing = parse_score_payload(text, allowed)
    return scores


_SOURCE_ID = re.compile(r"(?:^|\|\s*)source_id=([^\s|]+)")
_SUPERSEDES_FIELD = re.compile(r"(?:^|\|\s*)supersedes=([^\s|]+)")
_EXPLICIT_SUPERSEDES = re.compile(r"explicitly supersedes\s+([^\s.,;]+)", re.I)
_NONE = {"", "none", "null", "-", "the"}


def serialized_source_id(line: str) -> str | None:
    match = _SOURCE_ID.search(line or "")
    if not match:
        return None
    value = match.group(1).strip().rstrip(".,;")
    return value or None


def serialized_supersedes(line: str) -> list[str]:
    found: list[str] = []
    raw = line or ""
    for match in _SUPERSEDES_FIELD.finditer(raw):
        value = match.group(1).strip().rstrip(".,;")
        if value and value.lower() not in _NONE:
            found.append(value)
    for match in _EXPLICIT_SUPERSEDES.finditer(raw):
        value = match.group(1).strip().rstrip(".,;")
        if value and value.lower() not in _NONE:
            found.append(value)
    return found


def claims_explicit_supersession(line: str) -> bool:
    raw = line or ""
    return bool(re.search(r"explicitly supersedes", raw, re.I)) or bool(serialized_supersedes(raw))


def explicit_supersession_among(lines: list[str], tied) -> bool:
    """True only when a tied line explicitly supersedes another tied line.

    Equal-authority, equal-date records with no supersession must stay tied
    so official fate_coverage.forward_signal_tie can withhold them.
    """
    indexes = [index for index in tied if type(index) is int and 0 <= index < len(lines)]
    if len(indexes) < 2:
        return False
    source_ids = {serialized_source_id(lines[index]) for index in indexes}
    source_ids.discard(None)
    for index in indexes:
        line = lines[index]
        own = serialized_source_id(line)
        for sid in serialized_supersedes(line):
            if sid in source_ids and sid != own:
                return True
        if re.search(r"explicitly supersedes", line or "", re.I):
            others = [other for other in indexes if other != index]
            if any(not re.search(r"explicitly supersedes", lines[other] or "", re.I) for other in others):
                return True
    return False


def looks_like_evidence_query(text: str) -> bool:
    raw = text or ""
    return raw.startswith("source_id=") or " | authority=" in raw or "authorized value" in raw


def _system_prompt(question: str) -> str:
    return REVERSE_SYSTEM if looks_like_evidence_query(question) else PROBE_SYSTEM


def _complete_batch(question: str, batch: list[tuple[int, str]], *, retry: bool = False, tie_break: bool = False, system: str | None = None):
    record = _payload(question, batch, retry=retry, tie_break=tie_break)
    messages = [
        {"role": "system", "content": system or _system_prompt(question)},
        {"role": "user", "content": json.dumps(record, ensure_ascii=False)},
    ]
    return bound_complete(
        messages,
        temperature=0.0,
        max_tokens=COMPLETION_TOKENS + 12 * len(batch),
        response_format={
            "type": "json_schema",
            "json_schema": {"name": PROBE_POLICY, "schema": _schema_for([index for index, _ in batch])},
        },
        timeout=float(os.environ.get("VALHALLA_TEST_FATE_PROBE_TIMEOUT") or 300),
    )


def _score_batch(question: str, batch: list[tuple[int, str]], *, tie_break: bool = False) -> tuple[dict[int, float], dict[str, Any]]:
    info = status() or {}
    allowed = {index for index, _ in batch}
    entry = {
        "purpose": "fate_probe",
        "model": info.get("model"),
        "base_url": info.get("base_url"),
        "protocol": info.get("protocol"),
        "source": info.get("source"),
        "n_lines": len(batch),
        "ids": [index for index, _ in batch],
        "question_preview": (question or "")[:160],
        "retried": False,
        "tie_break": tie_break,
    }
    t0 = time.perf_counter()
    try:
        result = _complete_batch(question, batch, retry=False, tie_break=tie_break)
        entry["seconds"] = round(time.perf_counter() - t0, 3)
        entry["usage"] = result.usage
        entry["reported_model"] = result.model
        entry["raw_preview"] = (result.text or "")[:400]
        finish = None
        try:
            finish = (result.raw or {}).get("choices", [{}])[0].get("finish_reason")
        except Exception:
            finish = None
        entry["finish_reason"] = finish
        truncated = finish in {"length", "max_tokens"}
        try:
            scores, missing = parse_score_payload(result.text, allowed)
        except (json.JSONDecodeError, ValueError) as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["window_limit"] = False
            entry["truncated"] = True
            _record(entry)
            raise WindowLimitError(f"truncated or invalid Fate probe JSON: {exc}") from exc
        if truncated and len(batch) > 1:
            entry["ok"] = False
            entry["truncated"] = True
            entry["n_positive"] = len(scores)
            entry["missing_ids"] = sorted(missing)
            _record(entry)
            raise WindowLimitError("Fate probe completion was truncated")
        if missing and not truncated:
            retry = _complete_batch(question, batch, retry=True, tie_break=tie_break)
            entry["retried"] = True
            entry["seconds"] = round(time.perf_counter() - t0, 3)
            # Keep both usage totals when present.
            usage = dict(entry.get("usage") or {})
            extra = retry.usage or {}
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if key in extra and isinstance(extra[key], (int, float)):
                    usage[key] = int(usage.get(key) or 0) + int(extra[key])
            entry["usage"] = usage
            entry["reported_model"] = retry.model
            entry["raw_preview"] = (retry.text or "")[:400]
            try:
                retry_finish = (retry.raw or {}).get("choices", [{}])[0].get("finish_reason")
            except Exception:
                retry_finish = None
            entry["finish_reason"] = retry_finish
            retry_truncated = retry_finish in {"length", "max_tokens"}
            try:
                scores, missing = parse_score_payload(retry.text, allowed)
            except (json.JSONDecodeError, ValueError) as exc:
                entry["ok"] = False
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["truncated"] = True
                entry["window_limit"] = False
                _record(entry)
                raise WindowLimitError(f"truncated or invalid Fate probe JSON on retry: {exc}") from exc
            if retry_truncated and len(batch) > 1 and missing:
                entry["ok"] = False
                entry["truncated"] = True
                entry["n_positive"] = len(scores)
                entry["missing_ids"] = sorted(missing)
                _record(entry)
                raise WindowLimitError("Fate probe completion was truncated")
        entry["ok"] = True
        entry["n_positive"] = len(scores)
        entry["missing_ids"] = sorted(missing)
        _record(entry)
        return scores, entry
    except WindowLimitError:
        raise
    except Exception as exc:
        entry["ok"] = False
        entry["seconds"] = round(time.perf_counter() - t0, 3)
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["window_limit"] = _is_window_error(exc)
        _record(entry)
        if entry["window_limit"]:
            raise WindowLimitError(str(exc)) from exc
        raise


def _pack_batches(question: str, lines: list[str]) -> list[list[tuple[int, str]]]:
    if not lines:
        return []
    items = list(enumerate(lines))
    # Measure overhead with an empty line list once, then add lines.
    empty_user = json.dumps({"query": question, "question": question, "ids_required": [], "lines": []}, ensure_ascii=False)
    overhead = model_binding.token_count(PROBE_SYSTEM) + model_binding.token_count(empty_user) + 32
    budget = max(256, PROMPT_TOKEN_BUDGET - overhead)
    batches: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    used = 0
    for index, text in items:
        # Reserve the per-line score output too; otherwise a large complete
        # input repeatedly truncates at the old fixed 384-token response.
        piece = model_binding.token_count(json.dumps({"id": index, "text": text}, ensure_ascii=False)) + 14
        if current and (used + piece > budget or len(current) >= MAX_LINES_PER_BATCH):
            batches.append(current)
            current = []
            used = 0
        if not current and piece > budget:
            # A single line still has to be attempted; the complete() call
            # records a window limit if the bound model rejects it.
            batches.append([(index, text)])
            current = []
            used = 0
            continue
        current.append((index, text))
        used += piece
    if current:
        batches.append(current)
    return batches


def score_lines(question: str, lines: list[str]) -> tuple[dict[int, float], list[dict[str, Any]]]:
    """Score every corpus line with the bound model, batching to fit n_ctx."""
    if os.environ.get("VALHALLA_SKIP_FATE_PROBE", "").strip().lower() in {"1", "true", "yes", "on"}:
        # Probe-free mode: no bound-model line scoring at all.
        return {}, []
    bound_model()
    batches = _pack_batches(question, lines)
    merged: dict[int, float] = {}
    traces: list[dict[str, Any]] = []
    for batch in batches:
        try:
            scores, entry = _score_batch(question, batch)
            merged.update(scores)
            traces.append(entry)
        except WindowLimitError:
            if len(batch) == 1:
                raise
            mid = max(1, len(batch) // 2)
            left, left_traces = score_lines_subset(question, batch[:mid])
            right, right_traces = score_lines_subset(question, batch[mid:])
            merged.update(left)
            merged.update(right)
            traces.extend(left_traces)
            traces.extend(right_traces)
    if merged:
        top = max(merged.values())
        tied = sorted(index for index, value in merged.items() if value == top)
        if len(tied) >= 2 and explicit_supersession_among(lines, tied):
            batch = [(index, lines[index]) for index in tied if 0 <= index < len(lines)]
            try:
                broken, entry = _score_batch(question, batch, tie_break=True)
                traces.append(entry)
                distinguished = len({broken.get(index) for index in tied}) > 1
                if distinguished:
                    for index in tied:
                        value = broken.get(index, 0.0)
                        if value > 0:
                            merged[index] = value
                        else:
                            merged.pop(index, None)
            except WindowLimitError:
                pass
    return merged, traces


def score_lines_subset(question: str, batch: list[tuple[int, str]]) -> tuple[dict[int, float], list[dict[str, Any]]]:
    if not batch:
        return {}, []
    try:
        scores, entry = _score_batch(question, batch)
        return scores, [entry]
    except WindowLimitError:
        if len(batch) == 1:
            raise
        mid = max(1, len(batch) // 2)
        left, left_traces = score_lines_subset(question, batch[:mid])
        right, right_traces = score_lines_subset(question, batch[mid:])
        left.update(right)
        return left, left_traces + right_traces


_STRUCTURE_CACHE: dict[str, dict[str, Any]] = {}


def infer_question(session: dict, question: str, *, session_key=None,
                   store=None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Official Fate probe: one bound-model scoring of the workspace corpus."""
    lines = list(session.get("corpus") or [])
    from valhalla_server.structure_signal_field import assign_and_compute
    structure_scores, structure_field = assign_and_compute(
        question, lines, cache=_STRUCTURE_CACHE, session_key=session_key, store=store
    )
    if structure_field:
        scores, traces = structure_scores, structure_field.get("probe_calls") or []
    else:
        scores, traces = score_lines(question, lines)
    ranked = sorted(scores, key=lambda index: (-scores[index], index))
    values = [scores[index] for index in ranked]
    leader = ranked[0] if ranked else None
    window = any(entry.get("window_limit") for entry in traces)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": len(traces)}
    for entry in traces:
        chunk = entry.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if key in chunk and isinstance(chunk[key], (int, float)):
                usage[key] += int(chunk[key])
    assigned_answer = ((structure_field or {}).get("answer_assignment") or {}).get("answer")
    row = {
        "fog_decision": {
            "decision": "emit" if scores else "withhold",
            "reason": "bound_model_ready" if scores else "bound_model_no_scores",
        },
        "fate_grasp": {
            "candidate_indices": ranked,
            "candidate_scores": values,
            "alg_delta_rel": MARGIN_FLOOR,
            "alg_delta_rel_source": "official_bound_model_margin_floor",
            "probe_backend": "bound_model",
        },
        "retrieval_corpus_idx": leader,
        "model_binding": status(),
        "probe_backend": "bound_model",
        "probe_usage": usage,
        "probe_calls": traces,
        "window_limit": window,
        "structure_signal_field": structure_field or None,
    }
    if assigned_answer:
        row["answer"] = assigned_answer
    returned = {
        "corpus": lines,
        "probe_backend": "bound_model",
        "model_binding": status(),
    }
    return row, returned


def uses_bound_model() -> bool:
    return model_binding.resolve() is not None
