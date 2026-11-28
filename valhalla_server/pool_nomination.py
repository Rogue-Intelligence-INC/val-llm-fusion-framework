"""Write-pool nomination: probe ⊕ Valhalla signal channels.

Probe scores remain a quality channel. Admission also takes sequence members,
grounded selection-option members, and (for selection questions) representatives
from large probe-dark contiguous field regions so one-sided probe zeros cannot
keep an entire document out of the check/write pool.
"""
from __future__ import annotations

from typing import Any

from valhalla_server.multi_strength import multi_strength_indexes
from valhalla_server.sequence_signals import (
    detect_sequence_structure,
    line_organization_mass,
    line_signal_id,
    sequence_include_indexes,
)

# Large dark span: at least this many lines, or this fraction of the corpus.
DARK_MIN_LINES = 8
DARK_MIN_FRACTION = 0.15
# Max representatives nominated per dark field span.
FIELD_REPS_PER_SPAN = 4
# Probe positives must not already span most of the corpus.
LIT_COVERAGE_MAX = 0.70


def _native_map(responses) -> dict[int, float]:
    out: dict[int, float] = {}
    if not isinstance(responses, dict):
        return out
    for key, value in responses.items():
        if type(key) is not int:
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if score > 0 and score == score:
            out[key] = score
    return out


def _contiguous_dark_spans(n: int, native: dict[int, float]) -> list[tuple[int, int]]:
    """Inclusive (start, end) spans where every line has native <= 0."""
    spans: list[tuple[int, int]] = []
    start = None
    for index in range(n):
        dark = native.get(index, 0.0) <= 0
        if dark:
            if start is None:
                start = index
        elif start is not None:
            spans.append((start, index - 1))
            start = None
    if start is not None:
        spans.append((start, n - 1))
    return spans


def _span_len(span: tuple[int, int]) -> int:
    return span[1] - span[0] + 1


def _large_span(span: tuple[int, int], n: int) -> bool:
    need = max(DARK_MIN_LINES, int(n * DARK_MIN_FRACTION + 0.999))
    return _span_len(span) >= need


def _field_representatives(span: tuple[int, int], corpus, *, limit: int = FIELD_REPS_PER_SPAN) -> list[int]:
    """Evenly spaced field samples across the span, then organization-mass fill."""
    start, end = span
    if start > end or not (0 <= start < len(corpus)):
        return []
    end = min(end, len(corpus) - 1)
    width = end - start
    picks: list[int] = []
    # Spread samples so a long dark document is not only endpoints.
    slots = max(limit, 3)
    for step in range(slots):
        if slots == 1:
            index = start
        else:
            index = start + int(round(width * step / (slots - 1)))
        index = max(start, min(end, index))
        if index not in picks:
            picks.append(index)
    ranked = sorted(
        range(start, end + 1),
        key=lambda index: (-line_organization_mass(corpus[index]), index),
    )
    for index in ranked:
        if index not in picks:
            picks.append(index)
        if len(picks) >= limit:
            break
    return picks[:limit]


def probe_dark_field_indexes(
    question: str,
    corpus,
    responses=None,
    *,
    choice_signals: dict[str, Any] | None = None,
) -> list[tuple[int, str]]:
    """Nominate reps from large probe-dark regions (selection questions only)."""
    from valhalla_server.choice_signals import (
        infer_choice_options,
        looks_like_selection_question,
    )

    corpus = list(corpus or [])
    n = len(corpus)
    if n == 0:
        return []
    options = (choice_signals or {}).get("options") if isinstance(choice_signals, dict) else None
    if not isinstance(options, dict):
        options = infer_choice_options(question, corpus)
    is_selection = bool(
        looks_like_selection_question(question)
        or (options or {}).get("is_choice")
        or (isinstance(choice_signals, dict) and choice_signals.get("is_choice"))
    )
    if not is_selection:
        return []

    native = _native_map(responses)
    positives = sorted(native)
    if not positives:
        return []
    lit_lo, lit_hi = positives[0], positives[-1]
    if (lit_hi - lit_lo + 1) >= int(n * LIT_COVERAGE_MAX):
        # Probe already spans most of the field; no dark-region rescue.
        return []

    out: list[tuple[int, str]] = []
    seen: set[int] = set()
    dark = [span for span in _contiguous_dark_spans(n, native) if _large_span(span, n)]
    # Prefer spans fully outside the lit coverage [lit_lo, lit_hi]; only fall
    # back to large internal gaps when no external dark document remains.
    external = [span for span in dark if span[1] < lit_lo or span[0] > lit_hi]
    internal = [span for span in dark if span not in external]
    ordered = external if external else internal
    for span in ordered:
        for index in _field_representatives(span, corpus):
            if index in seen or index in native:
                continue
            # Touch materialization so each nominee carries a Valhalla sig_ id.
            _ = line_signal_id(corpus[index])
            out.append((index, "valhalla_field_signal"))
            seen.add(index)
    return out


def selection_member_indexes(
    choice_signals: dict[str, Any] | None,
) -> list[tuple[int, str]]:
    """Grounded option corpus members only (no bare labels)."""
    if not isinstance(choice_signals, dict):
        return []
    groups = choice_signals.get("option_groups") or []
    field = choice_signals.get("selection_field") or {}
    if not groups and isinstance(field, dict):
        groups = field.get("groups") or []
    out: list[tuple[int, str]] = []
    seen: set[int] = set()
    for group in groups:
        if not isinstance(group, dict):
            continue
        for index in group.get("member_indexes") or []:
            if type(index) is int and index not in seen:
                out.append((index, "selection_option_signal"))
                seen.add(index)
    for index in (field.get("ranked_indexes") or []) if isinstance(field, dict) else []:
        if type(index) is int and index not in seen:
            # ranked_indexes are also grounded members when decisive.
            out.append((index, "selection_option_signal"))
            seen.add(index)
    return out


def nominate_write_pool_indexes(
    question: str,
    corpus,
    responses=None,
    *,
    choice_signals: dict[str, Any] | None = None,
    extra_includes=None,
) -> list[tuple[int, str]]:
    """Union of probe / sequence / selection-member / field-dark nominations.

    Returns ``(index, method)`` tuples. Dedupes by index, first channel wins.
    """
    corpus = list(corpus or [])
    out: list[tuple[int, str]] = []
    seen: set[int] = set()

    def add(index, method: str):
        if type(index) is not int or index in seen:
            return
        if not (0 <= index < len(corpus)):
            return
        out.append((index, method))
        seen.add(index)

    for index in multi_strength_indexes(
        question, corpus, responses=responses,
        line_signals=(
            None
            if isinstance(choice_signals, dict) and choice_signals.get("option_only")
            else (choice_signals or {}).get("line_signals") if isinstance(choice_signals, dict) else None
        ),
    ):
        add(index, "multi_strength_signal")

    structure = detect_sequence_structure(question, corpus)
    for index, method in sequence_include_indexes(structure, responses, corpus=corpus):
        add(index, method or "sequence_id_signal")

    for index, method in selection_member_indexes(choice_signals):
        add(index, method)

    for index, method in probe_dark_field_indexes(
        question, corpus, responses, choice_signals=choice_signals,
    ):
        add(index, method)

    for item in extra_includes or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            add(item[0], item[1] or "extra_include")
        elif type(item) is int:
            add(item, "extra_include")

    return out
