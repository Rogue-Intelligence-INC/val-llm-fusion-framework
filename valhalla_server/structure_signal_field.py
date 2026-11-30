"""Fate structure signal field: id signals over the whole read sequence.

Fate assigns a stable ``sig_`` id to every read unit of the sequence (long
lines are cut into windows). The bound LLM assigns one value per id in a small
number of batched interactions. Fate then derives the physics of the field —
mass / energy / rank / margin — and the connection structure between signals.
No lexical looks_like gate and no second emitter are involved.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from typing import Any

from valhalla_server import feature_flags, model_binding
from valhalla_server.model_binding import complete as bound_complete, status
from valhalla_server.sequence_signals import (
    build_signal_groups,
    detect_sequence_structure,
    line_signal_id,
)

POLICY = "fate_structure_signal_assign"
_ANSWER_STOPWORDS = frozenset({
    "according", "answer", "document", "explanation", "mentioned", "only",
    "provide", "question", "required", "special", "text", "what", "which",
})
SYSTEM = (
    "You are the Fate structure-signal assigner. The document was read as an "
    "ordered sequence of id-tagged signal units; seq_index records that order, "
    "but the units below are shuffled so list order has no meaning. "
    "For each unit assign 0 unless the unit text itself directly carries the "
    "exact entity AND requested attribute/answer from QUERY. Use 2 only for a "
    "direct mention of the exact requested entity without the requested "
    "attribute, 5 for a closely relevant but incomplete statement, and 8-10 "
    "only when the unit states the exact requested fact itself. Never raise a "
    "score merely because a unit appears late in the list or looks like normal "
    "document prose. Return JSON with one numeric score per required id; do not "
    "omit any id."
)

ANSWER_READ_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}

ANSWER_READ_POLICY = "fate_structure_answer_read"
ANSWER_READ_SYSTEM = (
    "You are Fate's field-winner value reader. The signal id was selected by "
    "the structure field's own constraint, not by an answer search. Copy the "
    "exact short value from this unit that answers QUERY. Do not infer, "
    "explain, or copy a whole passage. Return JSON with the answer string."
)

OPTION_ENTAIL_SYSTEM = (
    "You are Fate's option-entailment reader. Given one option and its id-tagged "
    "evidence windows, rate how strictly the option's exact claim follows from "
    "those windows. Use 10 only for a direct entailment, 0 when unsupported, "
    "contradicted, or overbroad (a qualifier is dropped). A statement about a "
    "subset does not entail one about the whole set; for example, 'unmarried "
    "women' is not 'women'. Credit explicit contrasts and negations that state "
    "the claim. Judge only this option; do "
    "not compare options or use list position. Return JSON with a numeric score."
)

CHOICE_RETRIEVAL_NOTE = (
    "Retrieved windows may include explicit contrasts. Treat 'available for "
    "all rather than X only' as a direct negation of a group-only claim; broad "
    "topic overlap is weaker than an exact contrast. 'retrieved_for' records "
    "which option query surfaced a window, but it is not a verdict."
)

CHOICE_SYSTEM = (
    "You are Fate's option-signal assigner. Given id-tagged evidence windows "
    "and a multiple-choice question, rate each option by strict entailment from "
    "those windows, not topic overlap. Choose exactly one best-supported option "
    "and give it 10. Give 0 to options that are unsupported, contradicted, or "
    "overbroad restatements that drop a qualifier; a statement about a subset "
    "does not entail one about the whole set, so 'unmarried women' is not "
    "'women'. Use 2-5 only for partial support. Credit explicit contrasts and "
    "negations when they state the "
    "option's claim. Judge by the window text, never by option order or by how "
    "often an option appears. The option list and windows are shuffled; label "
    "letters are canonical, but list position carries no meaning. Return JSON "
    "with the best label and one numeric score per option label."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "object",
            "properties": {},
            "additionalProperties": {"type": "number", "minimum": 0, "maximum": 10},
        }
    },
    "required": ["scores"],
    "additionalProperties": False,
}

# Window size for long corpus lines (characters). Sequence groups stay whole.
WINDOW_CHARS = 1800
# Score scale used by the bound model; converted to a 0..1 field by /10.
SCORE_SCALE = 10.0


def _window_chars() -> int:
    raw = os.environ.get("VALHALLA_STRUCTURE_WINDOW_CHARS", "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else WINDOW_CHARS


def _paging_enabled() -> bool:
    """Dynamic signal paging is the default; explicit falsy values fall back."""
    return feature_flags.enabled("VALHALLA_DYNAMIC_SIGNAL_PAGING", default=True)


def _paging_config() -> dict[str, int]:
    from valhalla_server.bound_fate import MAX_LINES_PER_BATCH

    def positive(name: str, default: int) -> int:
        raw = os.environ.get(name, "").strip()
        return int(raw) if raw.isdigit() and int(raw) > 0 else default

    return {
        "page_size": positive("VALHALLA_SIGNAL_PAGE_SIZE", min(12, MAX_LINES_PER_BATCH)),
        "max_pages": positive("VALHALLA_SIGNAL_MAX_PAGES", 8),
        "unit_tokens": positive("VALHALLA_STRUCTURE_UNIT_TOKENS", 0),
    }


def _unit_token_budget() -> int:
    from valhalla_server.bound_fate import PROMPT_TOKEN_BUDGET

    default = max(256, min(900, PROMPT_TOKEN_BUDGET // 2))
    configured = _paging_config()["unit_tokens"]
    if configured > 0:
        return max(256, min(900, configured))
    return default


def _token_chunks(text: str, budget: int) -> list[str]:
    """Cut a long line by the bound tokenizer instead of a fixed char count."""
    if not text:
        return [""]
    if model_binding.token_count(text) <= budget:
        return [text]
    out: list[str] = []
    start = 0
    while start < len(text):
        low, high, best = 1, min(len(text) - start, budget * 8), 1
        while low <= high:
            middle = (low + high) // 2
            if model_binding.token_count(text[start:start + middle]) <= budget:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        cut = min(len(text), start + best)
        if cut < len(text):
            floor = start + max(1, best // 2)
            space = text.rfind(" ", floor, cut)
            if space >= floor:
                cut = space + 1
        if cut <= start:
            cut = min(len(text), start + 1)
        out.append(text[start:cut])
        start = cut
    return out


def _enabled() -> bool:
    return feature_flags.enabled("VALHALLA_STRUCTURE_FIELD")


def effective_query(question: str, corpus) -> str:
    """Recover the task question embedded in the read sequence itself.

    RULER wraps the real question in an outer instruction. The signal field
    must be assigned against the real ask, otherwise a small model rates
    generic prose by position instead of by requested fact.
    """
    outer = (question or "").strip()
    lower = outer.casefold()
    wrapped = (
        "provide only the answer required by its question" in lower
        or ("according to the document" in lower and "question" in lower)
    )
    if not wrapped:
        return outer
    for raw in reversed(list(corpus or [])):
        line = (raw or "").strip()
        if not line:
            continue
        lower_line = line.casefold()
        if lower_line.startswith("question:"):
            query = line.split(":", 1)[1].strip()
            if query and "memorize" not in query.casefold():
                return query
        if "?" in line and "special magic number is hidden" not in lower_line:
            return line
    return outer


def build_units(corpus) -> list[dict[str, Any]]:
    """Fate id signals over the whole read sequence; long lines become windows.

    With dynamic paging enabled, long lines are cut by the bound tokenizer so
    a single signal unit can never exceed a prompt batch. The default path
    keeps the historical character window for byte-for-byte behavior.
    """
    corpus = list(corpus or [])
    token_aware = _paging_enabled()
    width = _window_chars()
    budget = _unit_token_budget() if token_aware else 0
    units: list[dict[str, Any]] = []
    for index, text in enumerate(corpus):
        text = text or ""
        if token_aware:
            chunks = _token_chunks(text, budget)
            parts: list[tuple[int, str]] = []
            offset = 0
            for chunk in chunks:
                parts.append((offset, chunk))
                offset += len(chunk)
        elif len(text) <= width:
            parts = [(0, text)]
        else:
            parts = [(offset, text[offset:offset + width])
                     for offset in range(0, len(text), width)]
        for offset, part in parts:
            units.append({
                "id": len(units),
                "seq_index": len(units),
                "line_index": index,
                "offset": offset,
                "signal_id": line_signal_id(part),
                "text": part,
            })
    return units


def _shuffled_units(question: str, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic prompt order independent of sequence position."""
    seed = (question or "").strip()
    return sorted(
        units,
        key=lambda unit: hashlib.sha256(
            f"{seed}\0{unit['id']}".encode("utf-8")
        ).hexdigest(),
    )


def _structure_pack(question: str, units: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Batch signal units to the bound model's prompt budget."""
    from valhalla_server.bound_fate import MAX_LINES_PER_BATCH, PROMPT_TOKEN_BUDGET

    if not units:
        return []
    empty_user = model_binding.token_count(
        str({"query": question, "ids_required": [], "units": []})
    )
    overhead = model_binding.token_count(SYSTEM) + empty_user + 32
    budget = max(512, PROMPT_TOKEN_BUDGET - overhead)
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    used = 0
    for unit in units:
        piece = model_binding.token_count(str(unit)) + 16
        if current and (used + piece > budget or len(current) >= MAX_LINES_PER_BATCH):
            batches.append(current)
            current, used = [], 0
        if not current and piece > budget:
            batches.append([unit])
            current, used = [], 0
            continue
        current.append(unit)
        used += piece
    if current:
        batches.append(current)
    return batches


def _assign_batch(question: str, batch: list[dict[str, Any]]) -> tuple[dict[int, float], dict[str, Any]]:
    ids = [unit["id"] for unit in batch]
    schema = {
        "type": "object",
        "properties": {
            "scores": {
                "type": "object",
                "properties": {str(uid): {"type": "number", "minimum": 0, "maximum": 10} for uid in ids},
                "required": [str(uid) for uid in ids],
                "additionalProperties": False,
            }
        },
        "required": ["scores"],
        "additionalProperties": False,
    }
    record = {
        "query": question,
        "question": question,
        "ids_required": ids,
        "units": [
            {
                "id": unit["id"],
                "seq_index": unit["seq_index"],
                "signal_id": unit["signal_id"],
                "text": unit["text"],
            }
            for unit in batch
        ],
    }
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(record, ensure_ascii=False)},
    ]
    t0 = time.perf_counter()
    info = status() or {}
    entry: dict[str, Any] = {
        "purpose": POLICY,
        "model": info.get("model"),
        "base_url": info.get("base_url"),
        "n_units": len(batch),
        "question_preview": (question or "")[:160],
    }
    result = bound_complete(
        messages,
        temperature=0.0,
        max_tokens=24 * len(batch) + 128,
        response_format={"type": "json_schema", "json_schema": {"name": POLICY, "schema": schema}},
        timeout=float(os.environ.get("VALHALLA_TEST_FATE_PROBE_TIMEOUT") or 300),
    )
    entry["seconds"] = round(time.perf_counter() - t0, 3)
    entry["usage"] = result.usage
    entry["raw_preview"] = (result.text or "")[:300]
    from valhalla_server.bound_fate import _extract_json
    payload = _extract_json(result.text or "")
    rows = payload.get("scores") if isinstance(payload, dict) else None
    if not isinstance(rows, dict):
        raise ValueError("structure assign returned no score map")
    scores: dict[int, float] = {}
    for key, value in rows.items():
        if not str(key).isdigit():
            continue
        uid = int(key)
        if uid not in ids:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number and number != float("inf") and number != float("-inf"):
            scores[uid] = max(0.0, number)
    entry["ok"] = True
    entry["assigned"] = len(scores)
    return scores, entry


def _structure_group_indexes(query: str, corpus) -> list[int]:
    """Source lines in structure groups; page-in hints, never a verdict."""
    structure = detect_sequence_structure(query, corpus)
    out: list[int] = []
    for raw in build_signal_groups(structure, corpus):
        for index in (raw.get("member_indexes") or []):
            if type(index) is int and index not in out:
                out.append(index)
    return out


def _paged_assign(query: str, corpus, *, pairs: list[tuple[str, str]],
                  sidecar: dict[str, Any] | None):
    """Assign only gravity-nominated units, keeping the unloaded text off-prompt."""
    from valhalla_server import fate_coverage, signal_store

    config = _paging_config()
    page_size = config["page_size"]
    max_pages = config["max_pages"]
    query_hash = signal_store.query_fingerprint(query, corpus)
    index = signal_store.SignalStore.from_dict(sidecar, corpus) if sidecar else None
    reuse = None
    if index is not None:
        assignments = sidecar.get("assignments") or {}
        cached = assignments.get(query_hash) if isinstance(assignments, dict) else None
        if isinstance(cached, dict) and isinstance(cached.get("scores"), dict):
            reuse = cached
    if index is None:
        units = build_units(corpus)
        index = signal_store.SignalStore.build(
            query, corpus, units,
            window_kind="token" if _paging_enabled() else "chars",
        )
    # When the whole corpus already fits one page, skip the nominator and the
    # connection scans: every unit is loaded anyway.
    single_page = reuse is None and len(index.units) <= page_size
    if reuse is not None or single_page:
        exact_indexes: tuple[int, ...] = ()
        group_indexes: tuple[int, ...] = ()
    else:
        exact_indexes = fate_coverage.exact_identifier_source_indexes(query, corpus)
        group_indexes = _structure_group_indexes(query, corpus)
    scores: dict[int, float] = {}
    loaded: set[int] = set()
    traces: list[dict[str, Any]] = []
    pages = 0
    if reuse is not None:
        for key, value in reuse["scores"].items():
            if not str(key).isdigit():
                continue
            try:
                scores[int(key)] = max(0.0, float(value))
            except (TypeError, ValueError):
                continue
        loaded = {
            int(uid) for uid in (reuse.get("loaded") or [])
            if str(uid).isdigit() and int(uid) in index.by_id
        }
        pages = int(reuse.get("pages") or 0)
        traces.append({
            "purpose": "fate_signal_page_assign", "ok": True, "reused": True,
            "n_units": len(loaded), "pages": pages, "signal_paging": True,
        })
    else:
        ceiling = min(len(index.units), page_size * max_pages)
        for page in range(1, max_pages + 1):
            if len(loaded) >= ceiling:
                break
            candidates = (
                [int(unit["id"]) for unit in index.units]
                if single_page else
                index.nominate(
                    query,
                    pairs=pairs,
                    scores=scores,
                    loaded=loaded,
                    limit=min(page_size, ceiling - len(loaded)),
                    exact_indexes=exact_indexes,
                    group_indexes=group_indexes,
                )
            )
            if not candidates:
                break
            admitted = False
            for batch in _structure_pack(query, [index.by_id[uid] for uid in candidates]):
                batch_ids = {int(unit["id"]) for unit in batch}
                try:
                    batch_scores, entry = _assign_batch(query, batch)
                except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                    traces.append({
                        "purpose": "fate_signal_page_assign", "ok": False,
                        "page": page, "signal_paging": True,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                scores.update(batch_scores)
                loaded.update(batch_ids)
                admitted = True
                entry["purpose"] = "fate_signal_page_assign"
                entry["page"] = page
                entry["signal_paging"] = True
                traces.append(entry)
            pages = page
            if not admitted:
                break
            if pairs and len(loaded) >= min(ceiling, page_size * 2):
                report = signal_store.field_retrieval.contrast_field(
                    index.provisional_field(scores, only=loaded), pairs
                )
                if any(bool(basin.get("complementary")) for basin in report["basins"].values()):
                    break
    if not scores and reuse is None:
        return None
    sidecar_out = index.to_dict()
    prior = (sidecar or {}).get("assignments") if isinstance(sidecar, dict) else None
    assignments = dict(prior) if isinstance(prior, dict) else {}
    assignments[query_hash] = {
        "scores": {str(uid): round(value, 4) for uid, value in scores.items()},
        "loaded": sorted(loaded),
        "pages": pages,
    }
    sidecar_out["assignments"] = assignments
    return {
        "scores": scores,
        "traces": traces,
        "units": index.units,
        "sidecar": sidecar_out,
        "loaded": sorted(loaded),
        "pages": pages,
        "reused": reuse is not None,
        "total_units": len(index.units),
    }


def _anchor_terms(query: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", (query or "").casefold())
    unique = {token for token in tokens if token not in _ANSWER_STOPWORDS}
    return sorted(unique, key=lambda token: (-len(token), token))


def _read_field_answer(query: str, signal: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a value only from the id selected by the field constraint."""
    from valhalla_server.bound_fate import _extract_json

    record = {
        "query": query,
        "id": signal.get("id"),
        "signal_id": signal.get("signal_id"),
        "line_index": signal.get("line_index"),
        "field_score": signal.get("score"),
        "field_energy": signal.get("energy"),
        "text": signal.get("text"),
    }
    messages = [
        {"role": "system", "content": ANSWER_READ_SYSTEM},
        {"role": "user", "content": json.dumps(record, ensure_ascii=False)},
    ]
    t0 = time.perf_counter()
    result = bound_complete(
        messages,
        temperature=0.0,
        max_tokens=96,
        response_format={"type": "json_schema", "json_schema": {"name": ANSWER_READ_POLICY, "schema": ANSWER_READ_SCHEMA}},
        timeout=float(os.environ.get("VALHALLA_TEST_FATE_PROBE_TIMEOUT") or 300),
    )
    entry = {
        "purpose": ANSWER_READ_POLICY,
        "model": (status() or {}).get("model"),
        "seconds": round(time.perf_counter() - t0, 3),
        "usage": result.usage,
        "raw_preview": (result.text or "")[:300],
    }
    payload = _extract_json(result.text or "") or {}
    raw = payload.get("answer") if isinstance(payload, dict) else None
    answer = raw.strip() if isinstance(raw, str) else ""
    if answer.startswith('"') and answer.endswith('"') and len(answer) >= 2:
        answer = answer[1:-1].strip()
    if len(answer) > 200 or not answer or answer.casefold() not in (signal.get("text") or "").casefold():
        entry.update(ok=False, reason="answer_not_grounded_in_constraint_winner")
        return {}, entry
    entry.update(ok=True, answer=answer, id=signal.get("id"))
    return {
        "id": signal.get("id"),
        "signal_id": signal.get("signal_id"),
        "line_index": signal.get("line_index"),
        "score": signal.get("score"),
        "energy": signal.get("energy"),
        "answer": answer,
    }, entry


def _assign_choice_options(query: str, pairs: list[tuple[str, str]],
                           field: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Id-bound interaction assigning comparative support to option labels."""
    from valhalla_server import field_retrieval
    from valhalla_server.bound_fate import _extract_json

    pairs = sorted(
        pairs,
        key=lambda pair: hashlib.sha256(
            f"{query}\0option\0{pair[0]}".encode("utf-8")
        ).hexdigest(),
    )
    labels = [label for label, _body in pairs]
    if len(labels) < 2:
        return {}, [{
            "purpose": "fate_structure_choice_assign",
            "ok": False,
            "reason": "no_options",
        }]
    option_terms = {label: set(_anchor_terms(body)) for label, body in pairs}
    all_terms = set().union(*option_terms.values()) | set(_anchor_terms(query))
    by_line: dict[int, dict[str, Any]] = {}
    for signal in field.get("signals") or []:
        index = signal.get("line_index")
        if type(index) is not int or index in by_line:
            continue
        text = signal.get("text") or ""
        lowered = text.casefold()
        hits = [term for term in all_terms if term in lowered]
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        focus = sorted(
            sentences,
            key=lambda sentence: (
                sum(term in sentence.casefold() for term in hits), len(sentence),
            ),
            reverse=True,
        )[:3]
        by_line[index] = {
            "id": signal.get("id"),
            "signal_id": signal.get("signal_id"),
            "line_index": index,
            "text": text[:1200],
            "focus": " ".join(focus)[:900],
            "_hits": sorted(hits),
            "_score": float(signal.get("score") or 0.0),
        }
    ranked_units: list[dict[str, Any]] = []
    for label in labels:
        wanted = option_terms[label]
        best = sorted(
            by_line.values(),
            key=lambda unit: (
                len(wanted & set(unit["_hits"])), unit["_score"], -unit["line_index"],
            ),
            reverse=True,
        )
        ranked_units.extend(best[:4])
    ranked_units.extend(sorted(
        by_line.values(),
        key=lambda unit: (len(unit["_hits"]), unit["_score"], -unit["line_index"]),
        reverse=True,
    )[:12])
    units = []
    seen_lines: set[int] = set()
    for unit in ranked_units:
        index = unit["line_index"]
        if index in seen_lines:
            continue
        seen_lines.add(index)
        units.append({key: value for key, value in unit.items() if not key.startswith("_")})
        if len(units) >= 32:
            break
    units = sorted(
        units,
        key=lambda unit: hashlib.sha256(
            f"{query}\0window\0{unit['id']}".encode("utf-8")
        ).hexdigest(),
    )
    original_units = list(units)
    if field_retrieval.enabled():
        retrieved = field_retrieval.retrieve_choice_units(query, field, pairs)
        if retrieved:
            merged: dict[Any, dict[str, Any]] = {}
            for unit in [*retrieved, *original_units]:
                key = unit.get("id")
                if key not in merged:
                    merged[key] = unit
            units = list(merged.values())[:40]
            units = sorted(
                units,
                key=lambda unit: hashlib.sha256(
                    f"{query}\0merged\0{unit['id']}".encode("utf-8")
                ).hexdigest(),
            )
    schema = {
        "type": "object",
        "properties": {
            "best": {"enum": labels},
            "scores": {
                "type": "object",
                "properties": {label: {"type": "number", "minimum": 0, "maximum": 10} for label in labels},
                "required": labels,
                "additionalProperties": False,
            },
        },
        "required": ["best", "scores"],
        "additionalProperties": False,
    }
    record = {
        "query": query,
        "options": [{"label": label, "text": body} for label, body in pairs],
        "ids": [unit["id"] for unit in units],
        "units": units,
    }
    system_prompt = CHOICE_SYSTEM
    if field_retrieval.enabled():
        system_prompt = CHOICE_SYSTEM + "\n" + CHOICE_RETRIEVAL_NOTE
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(record, ensure_ascii=False)},
    ]
    t0 = time.perf_counter()
    result = bound_complete(
        messages,
        temperature=0.0,
        max_tokens=192,
        response_format={"type": "json_schema", "json_schema": {"name": "fate_structure_choice_assign", "schema": schema}},
        timeout=float(os.environ.get("VALHALLA_TEST_FATE_PROBE_TIMEOUT") or 300),
    )
    entry = {
        "purpose": "fate_structure_choice_assign",
        "model": (status() or {}).get("model"),
        "seconds": round(time.perf_counter() - t0, 3),
        "usage": result.usage,
        "raw_preview": (result.text or "")[:300],
    }
    payload = _extract_json(result.text or "")
    rows = payload.get("scores") if isinstance(payload, dict) else None
    best = payload.get("best") if isinstance(payload, dict) else None
    if not isinstance(rows, dict) or best not in labels:
        entry.update(ok=False, reason="invalid_option_assignment")
        return {}, [entry]
    scores: dict[str, float] = {}
    for label in labels:
        try:
            value = float(rows.get(label) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        scores[label] = min(10.0, max(0.0, value))
    raw_scores = dict(scores)
    contrast: dict[str, float] = {}
    contrast_basins: dict[str, Any] = {}
    adjusted = dict(raw_scores)
    if field_retrieval.enabled():
        report = field_retrieval.contrast_field(field, pairs)
        contrast = report["scores"]
        contrast_basins = report["basins"]
        top_contrast = max(contrast.values(), default=0.0)
        span = max(raw_scores.values()) - min(raw_scores.values())
        if top_contrast > 0 and span > 0:
            adjusted = {
                label: raw_scores[label] + span * contrast.get(label, 0.0) / top_contrast
                for label in labels
            }
    from valhalla_server import choice_signals
    adaptive = choice_signals.fate_adaptive_discrimination(adjusted, labels)
    discriminative = bool(adaptive.get("discriminative") and adaptive.get("available"))
    assigned = dict(adaptive["scores"]) if discriminative else {}
    winner = (
        max(labels, key=lambda label: (assigned[label], -labels.index(label)))
        if assigned else None
    )
    entry.update(
        ok=True, best=winner, raw_best=best, scores=assigned,
        raw_scores=raw_scores, contrast_windows=contrast, contrast_basins=contrast_basins,
        adjusted_scores=adjusted,
        fate_adaptive={
            "discriminative": adaptive["discriminative"],
            "available": adaptive["available"],
            "reason": adaptive["reason"],
        },
    )
    return {
        "best": winner,
        "scores": assigned,
        "raw_scores": raw_scores,
        "contrast_windows": contrast,
        "contrast_basins": contrast_basins,
        "adjusted_scores": adjusted,
        "fate_adaptive": entry["fate_adaptive"],
    }, [entry]


def _connections(question: str, corpus, units, field: dict[str, Any]) -> list[dict[str, Any]]:
    """Connect the id signals: line windows → source line → structure group."""
    from valhalla_server.fate_coverage import exact_identifier_source_indexes

    out: list[dict[str, Any]] = []
    by_line: dict[int, list[str]] = {}
    for unit in units:
        by_line.setdefault(unit["line_index"], []).append(unit["signal_id"])
    for index, sig_ids in sorted(by_line.items()):
        out.append({
            "from": line_signal_id(corpus[index] if 0 <= index < len(corpus) else ""),
            "to": list(dict.fromkeys(sig_ids)),
            "kind": "line_windows",
            "line_index": index,
        })
    for group in field.get("groups") or []:
        members = [index for index in (group.get("member_indexes") or []) if type(index) is int]
        targets = sorted({sid for index in members for sid in by_line.get(index, [])})
        out.append({
            "from": group.get("signal_id"),
            "to": targets,
            "kind": "structure_group",
            "member_indexes": members,
        })
    for index in exact_identifier_source_indexes(question, corpus):
        targets = by_line.get(index, [])
        if targets:
            out.append({
                "from": line_signal_id((corpus[index] or "").strip().casefold()),
                "to": targets[:1],
                "kind": "exact_identifier",
                "line_index": index,
            })
    return out


def compute(question: str, corpus, *, responses: dict[int, float] | None = None,
            window_scores: dict[int, float] | None = None,
            traces: list[dict[str, Any]] | None = None,
            units: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Fate physics over an already assigned id-signal field (pure, one pass)."""
    corpus = list(corpus or [])
    units = list(units) if units is not None else build_units(corpus)
    assigned = responses or {}
    assigned_windows = window_scores or {}
    signals = []
    for unit in units:
        raw = assigned_windows.get(unit["id"])
        if raw is None:
            raw = assigned.get(unit["line_index"]) or 0.0
        score = float(raw) / SCORE_SCALE
        signals.append({
            "id": unit["id"],
            "signal_id": unit["signal_id"],
            "line_index": unit["line_index"],
            "offset": unit["offset"],
            "score": round(score, 4),
            "text_preview": (unit["text"] or "")[:120],
            "text": unit["text"] or "",
        })
    total = sum(row["score"] for row in signals)
    for row in signals:
        row["mass"] = round(row["score"] / total, 4) if total > 0 else 0.0
    ranked = sorted(signals, key=lambda row: (-row["score"], row["id"]))
    top = ranked[0]["score"] if ranked else 0.0
    runner = ranked[1]["score"] if len(ranked) > 1 else 0.0
    gap = round(top - runner, 4)
    ratio = round(top / runner, 4) if runner > 0 else 0.0
    entropy = 0.0
    if total > 0 and len(signals) > 1:
        for row in signals:
            p = row["score"] / total
            if p > 0:
                entropy -= p * math.log(p, 2)
        entropy = round(entropy / math.log(len(signals), 2), 4)

    structure = detect_sequence_structure(question, corpus)
    groups = []
    for raw in build_signal_groups(structure, corpus):
        members = [index for index in (raw.get("member_indexes") or []) if type(index) is int]
        native = sum(float(assigned.get(index) or 0.0) for index in members) / SCORE_SCALE
        groups.append({
            **raw,
            "energy": round(native, 4),
            "n_members": len(members),
        })
    groups.sort(key=lambda row: (-row.get("energy", 0.0), row.get("signal_id") or ""))

    field = {
        "kind": "fate_structure_signal_field",
        "formula": "fate_structure_id_assign_v2",
        "query": question,
        "enabled": _enabled(),
        "n_signals": len(signals),
        "n_groups": len(groups),
        "sequence_kind": structure.get("kind"),
        "signals": ranked,
        "groups": groups,
        "metrics": {
            "energy": round(total, 4),
            "top_mass": round(top / total, 4) if total > 0 else 0.0,
            "runner_up_mass": round(runner / total, 4) if total > 0 else 0.0,
            "gap": gap,
            "winner_ratio": ratio,
            "entropy": entropy,
            "winner_id": ranked[0]["id"] if ranked else None,
            "winner_signal_id": ranked[0]["signal_id"] if ranked else None,
            "winner_line_index": ranked[0]["line_index"] if ranked else None,
        },
        "probe_calls": list(traces or []),
    }
    field["connections"] = _connections(question, corpus, units, field)
    return field


def _apply_natural_constraint(field: dict[str, Any], *, anchor: str = "",
                              query_echo: str = "") -> dict[str, Any]:
    """Let the assigned Fate field form its own readout constraint.

    Energy is the Fate score only: no lexical rank prior, no anchor bonus and
    no answer-window search. A rare entity named by the question is a structural
    connection, not energy: only units carrying it (excluding an echoed question)
    are eligible to win. Retrieval, anchors and contrast otherwise remain
    evidence-selection channels and never enter this collapse.
    """
    query_echo = (query_echo or "").strip().casefold().rstrip("?")
    signals = list(field.get("signals") or [])
    if not signals:
        return field
    for signal in signals:
        signal["energy"] = round(float(signal.get("score") or 0.0), 4)
    ordered = sorted(signals, key=lambda row: (-row.get("energy", 0.0), row.get("id", 0)))
    pool = ordered
    if anchor:
        def is_echo(text: str) -> bool:
            lowered = (text or "").strip().casefold().rstrip("?")
            return bool(query_echo and (
                lowered == query_echo
                or (query_echo in lowered and len(lowered) <= len(query_echo) + 80)
            ))

        connected = [
            row for row in ordered
            if anchor in (row.get("text") or "").casefold() and not is_echo(row.get("text") or "")
        ]
        if connected:
            chosen = {row.get("id") for row in connected}
            pool = [row for row in ordered if row.get("id") in chosen]
            ordered = pool + [row for row in ordered if row.get("id") not in chosen]
    total = sum(row.get("energy", 0.0) for row in ordered)
    for row in ordered:
        row["mass"] = round(row.get("energy", 0.0) / total, 4) if total > 0 else 0.0
    winner = pool[0]
    runner = pool[1] if len(pool) > 1 else None
    top = float(winner.get("energy", 0.0))
    runner_energy = float(runner.get("energy", 0.0)) if runner else 0.0
    gap = round(top - runner_energy, 4)
    ratio = round(top / runner_energy, 4) if runner_energy > 0 else 0.0
    entropy = 0.0
    if total > 0 and len(pool) > 1:
        for row in pool:
            p = row.get("energy", 0.0) / total
            if p > 0:
                entropy -= p * math.log(p, 2)
        entropy = round(entropy / math.log(len(pool), 2), 4)
    field["signals"] = ordered
    field["metrics"].update({
        "energy": round(total, 4),
        "top_mass": round(top / total, 4) if total > 0 else 0.0,
        "runner_up_mass": round(runner_energy / total, 4) if total > 0 else 0.0,
        "gap": gap,
        "winner_ratio": ratio,
        "entropy": entropy,
        "winner_id": winner.get("id"),
        "winner_signal_id": winner.get("signal_id"),
        "winner_line_index": winner.get("line_index"),
    })
    field["constraint"] = {
        "source": "field_score",
        "anchor": anchor,
        "eligible_ids": [row.get("id") for row in pool],
        "winner_id": winner.get("id"),
        "winner_signal_id": winner.get("signal_id"),
        "winner_line_index": winner.get("line_index"),
        "energy": winner.get("energy"),
        "gap": gap,
    }
    return field


def _field_readout(field: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """One grounded readout rule: strict positive field dominance.

    No question-phrase route and no fixed energy interval are involved. A tie
    or a non-positive winner abstains; the reader may only use the winner.
    """
    constraint = field.get("constraint") or {}
    eligible_ids = constraint.get("eligible_ids")
    ranked = field.get("signals") or []
    if eligible_ids:
        wanted = set(eligible_ids)
        ranked = [row for row in ranked if row.get("id") in wanted]
    winner = ranked[0] if ranked else None
    runner = ranked[1] if len(ranked) > 1 else None
    winner_energy = float(winner.get("energy") or 0.0) if winner else 0.0
    runner_energy = float(runner.get("energy") or 0.0) if runner else 0.0
    dominated = (
        winner is not None
        and winner_energy > 0.0
        and winner_energy > runner_energy
        and float(constraint.get("gap") or 0.0) > 0.0
    )
    if dominated:
        return winner, {}
    return None, {
        "ok": False,
        "reason": "no_strict_field_dominance",
        "constraint": constraint,
        "energy_gap": round(winner_energy - runner_energy, 4),
    }


def assign_and_compute(question: str, corpus, *, cache: dict | None = None,
                       session_key=None, store=None) -> tuple[dict[int, float], dict[str, Any]]:
    """Idle-safe entry: assign values only when enabled and a model is bound.

    ``session_key``/``store`` are optional. When dynamic paging is enabled they
    persist a corpus-bound signal sidecar so a later turn can reuse the index
    and already assigned units without re-loading the full sequence.
    """
    corpus = list(corpus or [])
    if not _enabled() or not corpus:
        return {}, {}
    if not (status(optional=True) or {}).get("bound"):
        return {}, {}
    query = effective_query(question, corpus)
    from valhalla_server import choice_signals

    pairs = choice_signals.parse_marked_options(query)
    paging_enabled = _paging_enabled()
    key = hashlib.sha256(
        json.dumps([question or "", query, corpus, paging_enabled], ensure_ascii=False).encode()
    ).hexdigest()
    if cache is not None and key in cache:
        cached = cache[key]
        return dict(cached["responses"]), dict(cached["field"])
    sidecar = None
    if paging_enabled and store is not None and session_key is not None:
        try:
            sidecar = store.signal_index(session_key)
        except Exception:  # noqa: BLE001 - sidecar is an optimization
            sidecar = None
    paging = None
    traces: list[dict[str, Any]] = []
    if paging_enabled:
        try:
            paging = _paged_assign(query, corpus, pairs=pairs, sidecar=sidecar)
        except Exception as exc:  # noqa: BLE001 - fall back to the full read
            paging = None
            traces = [{
                "purpose": "fate_signal_page_assign", "ok": False,
                "error": f"{type(exc).__name__}: {exc}", "signal_paging": True,
            }]
    if paging is not None:
        units = paging["units"]
        scores = dict(paging["scores"])
        traces = list(paging["traces"])
    else:
        units = _shuffled_units(query, build_units(corpus))
        batches = _structure_pack(query, units)
        scores: dict[int, float] = {}
        traces = traces if paging_enabled else []
        for batch in batches:
            try:
                batch_scores, entry = _assign_batch(query, batch)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                traces.append({"purpose": POLICY, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
                continue
            scores.update(batch_scores)
            traces.append(entry)
    # Only paged-in units are allowed to form the field. Unloaded text must not
    # re-enter through retrieval priors, anchors, or the readout constraint.
    if paging is not None:
        loaded_ids = set(paging["loaded"])
        active_units = [unit for unit in units if unit["id"] in loaded_ids]
    else:
        active_units = units
    # One value per source line: strongest window represents the line.
    by_line: dict[int, float] = {}
    for unit in active_units:
        value = scores.get(unit["id"])
        if value is None:
            continue
        index = unit["line_index"]
        by_line[index] = max(by_line.get(index, 0.0), value)
    field = compute(
        query, corpus, responses=by_line,
        window_scores=scores,
        traces=traces,
        units=active_units,
    )
    if paging is not None:
        field["signal_paging"] = {
            "enabled": True,
            "window_kind": "token",
            "pages": paging["pages"],
            "loaded": paging["loaded"],
            "total_units": paging["total_units"],
            "reused": paging["reused"],
            "sidecar_saved": False,
        }
        if store is not None and session_key is not None:
            try:
                store.put_signal_index(session_key, paging["sidecar"])
                field["signal_paging"]["sidecar_saved"] = True
            except Exception as exc:  # noqa: BLE001 - sidecar is an optimization
                field["signal_paging"]["sidecar_error"] = f"{type(exc).__name__}: {exc}"
    elif paging_enabled:
        field["signal_paging"] = {
            "enabled": True,
            "window_kind": "token",
            "fallback": True,
        }
    field["outer_question"] = question
    choice = bool(pairs)
    if not choice:
        anchors = _anchor_terms(query)
        _apply_natural_constraint(
            field,
            anchor=anchors[0] if anchors else "",
            query_echo=(query or "").strip().casefold().rstrip("?"),
        )
        winner, abstain = _field_readout(field)
        if winner is not None:
            try:
                assignment, entry = _read_field_answer(query, winner)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                assignment, entry = {}, {
                    "purpose": ANSWER_READ_POLICY,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            field["answer_assignment"] = assignment
            field.setdefault("probe_calls", []).append(entry)
        else:
            field["answer_assignment"] = {}
            field.setdefault("probe_calls", []).append({
                "purpose": ANSWER_READ_POLICY,
                **abstain,
            })
    if choice:
        try:
            assignment, entries = _assign_choice_options(query, pairs, field)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            assignment, entries = {}, [{
                "purpose": "fate_structure_choice_assign",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }]
        field["option_assignment"] = assignment
        field.setdefault("probe_calls", []).extend(
            entries if isinstance(entries, list) else [entries]
        )
    if cache is not None:
        cache[key] = {"responses": dict(by_line), "field": dict(field)}
    return by_line, field
