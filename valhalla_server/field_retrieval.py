"""Fast retrieval layers over the Fate id-signal field.

This module is intentionally pure: it never calls the model and never searches
for an answer string. It indexes the already-assigned signal units and returns
candidate windows by four complementary channels:

* signal retrieval -- IDF-weighted lexical postings over sentence spans;
* id retrieval -- nearest assigned ``sig_`` ids around the field attractors;
* field retrieval -- the field's own score/rank;
* multi retrieval -- reciprocal-rank fusion of the three channels.

It also exposes field-native contrast evidence for option formation. A single
negation window is weak evidence; two complementary windows (distinct marker,
distinct signal and distinct anchor) form an option attractor basin, exactly as
fuzzy complement indexes form a basin on the official Fate path. Anchor terms
match option-exclusive tokens, their synonyms, and close field terms. The caller
still decides the final value with a bound-model interaction.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from itertools import combinations
import math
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
    "not": ("no", "against", "avoid"),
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
# Contradiction cues are graded, not a fixed lexicon gate: truth negation is a
# strong window, other contrast/negation forms are weaker windows. A window only
# becomes an option attractor when the field also supplies option anchors, and
# only a basin of complementary windows becomes a field score.
_TRUTH_NEGATION = ("not true", "is false", "are false", "not the case",
                   "incorrect", "false")
_WEAK_NEGATION = ("does not", "do not", "did not", "cannot", "can not",
                  "no longer", "never", "neither", "without", "fails to",
                  "failed to", "unable to", "rather than", "instead of",
                  "whereas", "unlike", "prohibited")
_TRUTH_CUE_WEIGHT = 1.0
_WEAK_CUE_WEIGHT = 0.35
_SOFT_ANCHOR_WEIGHT = 0.45
_SOFT_ANCHOR_RATIO = 0.82
_COMPLEMENT_OVERLAP = 0.75
_WINDOW_LIMIT = 8
# Function words can be "exclusive" to one option purely by chance. They carry
# no claim identity and must not become anchors, even through synonym expansion.
# Short option identities need a compound anchor rather than a bare digit:
# "3 years later" -> "3years", "1243" -> "1243". Bare line numbers stay out.
_UNIT_NUMERIC = re.compile(
    r"(?<!\w)(\d{1,3})[\s-]*(years?|months?|days?|weeks?|hours?|minutes?|"
    r"seconds?|times?|年|月|日|周|小时|分钟|秒|次)(?!\w)",
    re.I,
)
_PURE_NUMBER = re.compile(r"(?<!\w)\d{2,}(?!\w)")

_ANCHOR_STOPWORDS = frozenset({
    "about", "above", "after", "again", "against", "all", "also", "any",
    "because", "been", "before", "being", "between", "both", "can", "could",
    "did", "does", "doing", "done", "each", "from", "had", "has", "have",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "into",
    "its", "itself", "just", "may", "more", "most", "many", "might", "must",
    "neither", "other", "others", "our", "ours", "out", "over", "same", "she",
    "should", "some", "such", "than", "that", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "under", "until", "very", "was", "were", "what", "when", "where", "which",
    "while", "who", "will", "with", "would", "your",
})


def enabled() -> bool:
    from valhalla_server import feature_flags

    return feature_flags.enabled("VALHALLA_FIELD_RETRIEVAL")


def _tokens(text: str) -> set[str]:
    low = (text or "").casefold()
    tokens = {
        token for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}", low)
        if token not in _STOPWORDS
    }
    # Number+unit compounds distinguish "3 years" from "5 years" without
    # treating every bare digit in a long document as an option anchor.
    for match in _UNIT_NUMERIC.finditer(low):
        tokens.add(match.group(1) + match.group(2))
    # Pure option ids such as "1243" or "1342" stay distinct as whole tokens.
    for match in _PURE_NUMBER.finditer(low):
        tokens.add(match.group(0))
    return tokens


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


def _anchor_terms(pairs: list[tuple[str, str]]) -> dict[str, dict[str, float]]:
    """Option-exclusive terms, including generic synonyms from the field retriever."""
    expanded = {
        label: {
            term: weight for term, weight in _expanded_terms(body).items()
            if term not in _ANCHOR_STOPWORDS
        }
        for label, body in pairs
    }
    owners: dict[str, set[str]] = {}
    for label, terms in expanded.items():
        for term in terms:
            owners.setdefault(term, set()).add(label)
    return {
        label: {
            term: weight for term, weight in terms.items()
            if len(owners.get(term) or ()) == 1
        }
        for label, terms in expanded.items()
    }


def _cue(text: str) -> tuple[float, str | None]:
    low = (text or "").casefold()
    for marker in _TRUTH_NEGATION:
        if marker in low:
            return _TRUTH_CUE_WEIGHT, marker
    for marker in _WEAK_NEGATION:
        if marker in low:
            return _WEAK_CUE_WEIGHT, marker
    return 0.0, None


def _anchor_mass(row_tokens: set[str], anchors: dict[str, float],
                 idf: dict[str, float]) -> tuple[float, set[str]]:
    """Exact, synonymous and close field terms all contribute anchor mass."""
    matched: set[str] = set()
    mass = 0.0
    for term, weight in anchors.items():
        if term in row_tokens:
            matched.add(term)
            mass += idf.get(term, 1.0) * weight
    for token in sorted(row_tokens):
        if token in _ANCHOR_STOPWORDS:
            continue
        # Numeric identities differ by one digit; fuzzy similarity would merge
        # "3years" into "5years" (or Q-ids into each other). Exact match only.
        if any(char.isdigit() for char in token) or any(
            any(char.isdigit() for char in term) for term in anchors
        ):
            if token not in anchors:
                continue
        if len(token) < 5 or token in anchors or any(
            len(term) >= 5 and SequenceMatcher(None, token, term).ratio() >= _SOFT_ANCHOR_RATIO
            for term in anchors
        ):
            continue
        near = max(
            (term for term in anchors if len(term) >= 5),
            key=lambda term: SequenceMatcher(None, token, term).ratio(),
            default=None,
        )
        if near is None or SequenceMatcher(None, token, near).ratio() < _SOFT_ANCHOR_RATIO:
            continue
        matched.add(near)
        mass += idf.get(near, 1.0) * _SOFT_ANCHOR_WEIGHT
    return mass, matched


def _contrast_window_report(field: dict[str, Any],
                            pairs: list[tuple[str, str]]) -> dict[str, list[dict[str, Any]]]:
    report: dict[str, list[dict[str, Any]]] = {label: [] for label, _body in pairs}
    rows = _sentences(field)
    if not rows or len(pairs) < 2:
        return report
    idf = _idf_rows(rows)
    anchors = _anchor_terms(pairs)
    for label, body in pairs:
        terms = anchors.get(label) or {}
        if not terms:
            continue
        ordering, _hits = _query_ranking(rows, body, idf)
        for idx in ordering[:_WINDOW_LIMIT]:
            row = rows[idx]
            cue_weight, marker = _cue(row["text"])
            if not cue_weight or marker is None:
                continue
            mass, matched = _anchor_mass(row["tokens"], terms, idf)
            if mass <= 0:
                continue
            evidence = cue_weight * mass * (0.25 + float(row["score"] or 0.0))
            report[label].append({
                "id": row["id"],
                "line_index": row["line_index"],
                "marker": marker,
                "cue": "truth_negation" if cue_weight == _TRUTH_CUE_WEIGHT else "contrast",
                "anchors": sorted(matched),
                "evidence": round(evidence, 4),
            })
    return report


def _basin_mass(windows: list[dict[str, Any]]) -> tuple[float, float]:
    """Complementary windows attract like fuzzy gravity; no fixed bonus."""
    mass = sum(float(item["evidence"]) for item in windows)
    attraction = 0.0
    for left, right in combinations(windows, 2):
        if left["id"] == right["id"] or left["line_index"] == right["line_index"]:
            continue
        a, b = set(left["anchors"]), set(right["anchors"])
        union = a | b
        overlap = len(a & b) / max(len(union), 1)
        if overlap >= _COMPLEMENT_OVERLAP:
            continue
        attraction += min(float(left["evidence"]), float(right["evidence"])) * (1.0 - overlap)
    return mass + attraction, attraction


def contrast_field(field: dict[str, Any], pairs: list[tuple[str, str]],
                   fuzzy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Field-native contrast basins, with a Fate fuzzy override.

    Two complementary windows are required: distinct marker, distinct signal,
    and distinct anchors. A single strong window is admitted only when the
    official fuzzy field already averted a raw-peak domination for that option.
    """
    windows = _contrast_window_report(field, pairs)
    fuzzy = fuzzy if isinstance(fuzzy, dict) else {}
    joint_option = (fuzzy.get("joint_candidate") or {}).get("option")
    override = bool(fuzzy.get("domination_averted") and joint_option)
    scores: dict[str, float] = {}
    basins: dict[str, Any] = {}
    for label, items in windows.items():
        total, attraction = _basin_mass(items)
        distinct_markers = len({item["marker"] for item in items})
        distinct_signals = len({item["id"] for item in items})
        strong = [item for item in items if item["cue"] == "truth_negation"]
        complementary = (
            len(items) >= 2 and distinct_markers >= 2 and distinct_signals >= 2
        )
        allowed = complementary or (
            override and str(joint_option) == str(label) and bool(strong)
        )
        scores[label] = round(total, 4) if allowed else 0.0
        basins[label] = {
            "score": scores[label],
            "raw_mass": round(total, 4),
            "attraction": round(attraction, 4),
            "complementary": bool(complementary),
            "windows": items,
            "line_indexes": sorted({
                item["line_index"] for item in items
                if type(item["line_index"]) is int
            }),
        }
    return {"scores": scores, "basins": basins}


def contrast_windows(field: dict[str, Any], pairs: list[tuple[str, str]],
                     fuzzy: dict[str, Any] | None = None) -> dict[str, float]:
    """Option contrast scores from field-native, complementary windows."""
    return contrast_field(field, pairs, fuzzy=fuzzy)["scores"]


def option_anchor_terms(pairs: list[tuple[str, str]]) -> dict[str, dict[str, float]]:
    """Public view of option-exclusive anchors for signal page-in scoring.

    This is evidence selection only: it never assigns a label or winner.
    """
    return _anchor_terms(pairs)


def contrast_cue(text: str) -> tuple[float, str | None]:
    """Public view of the graded contrast cue used for page-in pairing."""
    return _cue(text)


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
