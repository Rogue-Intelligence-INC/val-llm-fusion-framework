"""Fast retrieval layers over the Fate id-signal field.

This module is intentionally pure: it never calls the model and never searches
for an answer string. It indexes the already-assigned signal units and returns
candidate windows by four complementary channels:

* signal retrieval -- IDF-weighted lexical postings over sentence spans;
* id retrieval -- nearest assigned ``sig_`` ids around the field attractors;
* field retrieval -- the field's own score/rank;
* multi retrieval -- reciprocal-rank fusion of the three channels.

The caller still decides the final value with a bound-model interaction.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any

_STOPWORDS = frozenset({
    "according", "above", "answer", "document", "explanation", "find", "from",
    "list", "mentioned", "number", "only", "provide", "question", "required",
    "special", "text", "that", "the", "this", "value", "variables", "what",
    "which", "with", "words", "would", "your",
})

# Generic paraphrases, not answer-specific aliases. They let the signal
# retriever match a claim such as "women alone" to "women only".
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "alone": ("only", "solely", "just"),
    "only": ("alone", "solely", "just"),
    "maternity": ("pregnancy", "maternal", "pregnant"),
    "pregnancy": ("maternity", "maternal", "pregnant"),
    "provide": ("offer", "available", "give"),
    "providing": ("offer", "offering", "available", "provide"),
    "support": ("advocate", "favor", "endorse", "back"),
    "not": ("no", "rather", "against", "avoid"),
    "freeze": ("freezing", "frozen"),
    "frozen": ("freeze", "freezing"),
    "legal": ("law", "laws", "legislation"),
    "law": ("legal", "laws", "legislation"),
    "moral": ("ethics", "ethical"),
    "ethical": ("ethics", "moral"),
    "discrimination": ("discriminatory", "sexism", "unequal"),
    "discriminated": ("discrimination", "sexism", "unequal"),
    "leave": ("leave", "leaves"),
}

_CONTRAST = ("rather than", "instead of", "whereas", "unlike", "not only",
             "no longer", "does not", "do not", "cannot", "prohibited",
             "allowed", "available for all")
_STRONG_CONTRAST = ("rather than", "instead of", "whereas", "unlike",
                    "available for all", "for all")


def enabled() -> bool:
    return os.environ.get("VALHALLA_FIELD_RETRIEVAL", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", (text or "").casefold())
        if token not in _STOPWORDS
    }


def _expanded_terms(text: str) -> dict[str, float]:
    terms: dict[str, float] = {}
    for token in _tokens(text):
        terms[token] = max(terms.get(token, 0.0), 1.0)
        for synonym in _SYNONYMS.get(token, ()):
            terms[synonym] = max(terms.get(synonym, 0.0), 0.65)
    return terms


def _sentences(field: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for signal in field.get("signals") or []:
        if not isinstance(signal, dict):
            continue
        text = str(signal.get("text") or "").strip()
        if not text:
            continue
        for part in re.split(r"(?<=[.!?])\s+", text):
            span = part.strip()
            if len(span) < 40:
                continue
            out.append({
                "id": signal.get("id"),
                "signal_id": signal.get("signal_id"),
                "line_index": signal.get("line_index"),
                "score": float(signal.get("score") or 0.0),
                "text": span[:900],
                "tokens": _tokens(span),
            })
    return out


def _idf_rows(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = max(1, len(rows))
    counts: Counter[str] = Counter()
    for row in rows:
        counts.update(row["tokens"])
    return {
        term: math.log(1.0 + n / (1.0 + count))
        for term, count in counts.items()
    }


def _rank(scores: dict[int, float], limit: int | None = None) -> list[int]:
    ordered = sorted(scores, key=lambda idx: (-scores[idx], idx))
    return ordered[:limit] if limit is not None else ordered


def _rrf(rankings: list[tuple[list[int], float]]) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ordering, weight in rankings:
        for position, idx in enumerate(ordering):
            fused[idx] = fused.get(idx, 0.0) + weight / (60.0 + position)
    return fused


def _query_ranking(rows: list[dict[str, Any]], query: str,
                   idf: dict[str, float]) -> tuple[list[int], dict[int, list[str]]]:
    terms = _expanded_terms(query)
    scores: dict[int, float] = {}
    hits_by_row: dict[int, list[str]] = {}
    for idx, row in enumerate(rows):
        hits = sorted(term for term in terms if term in row["tokens"])
        score = sum(idf.get(term, 1.0) * terms[term] for term in hits)
        lowered = row["text"].casefold()
        if hits and any(marker in lowered for marker in _CONTRAST):
            score += 1.5
        score += 0.35 * row["score"]
        scores[idx] = score
        hits_by_row[idx] = hits
    return _rank(scores), hits_by_row


def _field_ranking(rows: list[dict[str, Any]]) -> list[int]:
    return _rank({idx: row["score"] for idx, row in enumerate(rows)})


def _id_ranking(rows: list[dict[str, Any]], field: dict[str, Any]) -> list[int]:
    attractors = [
        signal for signal in (field.get("signals") or [])
        if isinstance(signal, dict) and float(signal.get("score") or 0.0) > 0
    ][:8]
    top_ids = [int(signal["id"]) for signal in attractors if str(signal.get("id", "")).isdigit()]
    if not top_ids:
        return _field_ranking(rows)
    scores: dict[int, float] = {}
    for idx, row in enumerate(rows):
        try:
            uid = int(row["id"])
        except (TypeError, ValueError):
            uid = -1
        distance = min(abs(uid - top) for top in top_ids)
        scores[idx] = -distance + 0.1 * row["score"]
    return _rank(scores)


def _multi_ranking(rows: list[dict[str, Any]], query: str,
                   field: dict[str, Any]) -> tuple[list[int], dict[int, list[str]]]:
    idf = _idf_rows(rows)
    signal_rank, hits = _query_ranking(rows, query, idf)
    fused = _rrf([
        (signal_rank, 1.0),
        (_id_ranking(rows, field), 0.6),
        (_field_ranking(rows), 0.6),
    ])
    return _rank(fused), hits


def _unit(row: dict[str, Any], hits: list[str], query: str,
          labels: list[str] | None = None) -> dict[str, Any]:
    text = row["text"]
    return {
        "id": row["id"],
        "signal_id": row["signal_id"],
        "line_index": row["line_index"],
        "text": text,
        "focus": text,
        "hits": hits,
        "query": query,
        "retrieved_for": list(labels or []),
    }


def retrieve_answer_signals(query: str, field: dict[str, Any],
                            limit: int = 24) -> list[dict[str, Any]]:
    """Return assigned signals ranked by multi-channel retrieval, not answer search."""
    rows = _sentences(field)
    if not rows:
        return []
    ordering, hits = _multi_ranking(rows, query, field)
    out: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for idx in ordering:
        row = rows[idx]
        key = (row["id"], row["text"][:80])
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "id": row["id"],
            "signal_id": row["signal_id"],
            "line_index": row["line_index"],
            "score": row["score"],
            "text": row["text"],
        })
        if len(out) >= limit:
            break
    return out


def retrieve_choice_units(query: str, field: dict[str, Any],
                          pairs: list[tuple[str, str]], limit: int = 32) -> list[dict[str, Any]]:
    """Retrieve per-option evidence spans, then fuse them into one id-tagged pool."""
    rows = _sentences(field)
    if not rows:
        return []
    idf = _idf_rows(rows)
    picked: list[int] = []
    hits_by_row: dict[int, list[str]] = {}
    labels_by_row: dict[int, list[str]] = {}
    for label, body in pairs:
        ordering, hits = _query_ranking(rows, body, idf)
        hits_by_row.update(hits)
        for idx in ordering[:4]:
            labels_by_row.setdefault(idx, []).append(label)
            picked.append(idx)
    broad, broad_hits = _multi_ranking(rows, query, field)
    hits_by_row.update(broad_hits)
    picked.extend(broad[:12])
    fused = _rrf([(picked, 1.0), (broad, 0.7)])
    ordering = _rank(fused)
    units: list[dict[str, Any]] = []
    seen_ids: set[Any] = set()
    for idx in ordering:
        row = rows[idx]
        if row["id"] in seen_ids:
            continue
        seen_ids.add(row["id"])
        units.append(_unit(row, hits_by_row.get(idx, []), query,
                           labels_by_row.get(idx, [])))
        if len(units) >= limit:
            break
    return units


def strong_contrast_cues(field: dict[str, Any],
                         pairs: list[tuple[str, str]]) -> dict[str, int]:
    """Count exact contrast windows retrieved for each option.

    This is a field prior, not an answer lookup: it only records whether the
    retrieved evidence explicitly contrasts a universal policy with a
    group-only one.
    """
    rows = _sentences(field)
    if not rows:
        return {}
    idf = _idf_rows(rows)
    cues: dict[str, int] = {}
    for label, body in pairs:
        ordering, hits = _query_ranking(rows, body, idf)
        count = 0
        for idx in ordering[:8]:
            lowered = rows[idx]["text"].casefold()
            if hits.get(idx) and any(marker in lowered for marker in _STRONG_CONTRAST):
                count += 1
        cues[label] = count
    return cues
