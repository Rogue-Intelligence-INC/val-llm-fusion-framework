"""Fate passive answer-set recognition (not looks_like).

Multi-sequence / multi-peak fields are sensed passively. Complementary peaks
fold into one answer set. The set kind is a Fate formula output; LLM process
only analyzes option vs content after the set exists.
"""

from __future__ import annotations

from typing import Any

SET_DISCRETE = "discrete_options"
SET_OPEN = "open_span"
SET_FUZZY = "fuzzy_opposition"
SET_NONE = "none"

# Recognition formula thresholds (pretrainable slots).
MIN_PEAKS_FOR_SET = 2
SHARP_MASS_GAP = 0.30
DISCRETE_CONF = 0.82
DISCRETE_LABEL_ONLY_CONF = 0.58
FUZZY_CONF = 0.62
OPEN_SEQ_CONF = 0.48
OPEN_FALLBACK_CONF = 0.28


def detect_fate_answer_set(
    question: str,
    corpus,
    *,
    responses: dict[int, float] | None = None,
    options_seed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Passive Fate recognition → one answer-set descriptor.

    ``options_seed`` may come from option↔corpus signal connect (labels/bodies).
    It is a complementary channel, **not** a looks_like gate.
    """
    from valhalla_server.choice_signals import (
        infer_choice_options,
        selection_option_bodies_ready,
        selection_options_identified,
    )
    from valhalla_server.multi_strength import multi_strength_indexes
    from valhalla_server.sequence_signals import (
        detect_sequence_structure,
        integrated_energy_field,
    )

    corpus = list(corpus or [])
    responses = dict(responses or {})
    seed = options_seed if isinstance(options_seed, dict) else infer_choice_options(question, corpus)
    structure = detect_sequence_structure(question, corpus)
    strong = multi_strength_indexes(question, corpus, responses=responses)
    n_strong = len(strong)
    n_seq = int(structure.get("n_groups") or 0) if structure.get("is_sequence") else 0

    energy = None
    similar = False
    ranked: list[int] = []
    if structure.get("is_sequence"):
        energy = integrated_energy_field(structure, corpus, responses)
        similar = bool(energy.get("similar_groups"))
        ranked = [i for i in (energy.get("ranked_indexes") or []) if type(i) is int]

    labels = list(seed.get("options") or [])
    discrete = selection_options_identified(seed) and len(labels) >= MIN_PEAKS_FOR_SET
    bodies = selection_option_bodies_ready(seed) if discrete else False

    # --- Fate recognition formula (structure first; lexical seed is one channel) ---
    if discrete and bodies:
        set_kind = SET_DISCRETE
        confidence = DISCRETE_CONF
        members = list(ranked) or list(strong)
        n_peaks = max(len(labels), n_strong, n_seq)
    elif discrete:
        set_kind = SET_DISCRETE
        confidence = DISCRETE_LABEL_ONLY_CONF
        members = list(ranked) or list(strong)
        n_peaks = max(len(labels), n_strong, n_seq)
    elif n_strong >= MIN_PEAKS_FOR_SET or n_seq >= MIN_PEAKS_FOR_SET:
        # Multiple complementary / opposing peaks without marked options.
        masses = sorted((float(responses.get(i) or 0.0) for i in strong), reverse=True)
        gap = (masses[0] - masses[1]) if len(masses) >= 2 else 1.0
        set_kind = SET_FUZZY if (similar or gap < SHARP_MASS_GAP) else SET_OPEN
        confidence = FUZZY_CONF if set_kind == SET_FUZZY else OPEN_SEQ_CONF
        members = list(dict.fromkeys(list(strong) + ranked))
        n_peaks = max(n_strong, n_seq)
    elif structure.get("is_sequence") or corpus:
        # Single span / freeform user ask — still an answer set for LLM analysis.
        set_kind = SET_OPEN
        confidence = OPEN_SEQ_CONF if structure.get("is_sequence") else OPEN_FALLBACK_CONF
        members = list(ranked) or list(strong) or list(range(min(8, len(corpus))))
        n_peaks = max(1, n_seq, n_strong)
    else:
        set_kind = SET_NONE
        confidence = 0.0
        members = []
        n_peaks = 0

    complementarity = _complementarity_score(
        n_peaks=n_peaks,
        similar=similar,
        discrete=discrete,
        n_strong=n_strong,
        n_seq=n_seq,
    )
    return {
        "set_kind": set_kind,
        "confidence": round(float(confidence), 4),
        "complementarity": round(float(complementarity), 4),
        "n_peaks": int(n_peaks),
        "n_strong": int(n_strong),
        "n_sequence_groups": int(n_seq),
        "member_indexes": [i for i in members if type(i) is int][:64],
        "similar_groups": bool(similar),
        "is_sequence": bool(structure.get("is_sequence")),
        "sequence_kind": structure.get("kind"),
        "options_seed": seed,
        "formula": "fate_passive_multi_peak_complementarity_v2",
        "options_scheme": seed.get("scheme"),
        "needs_llm_process": set_kind != SET_NONE,
    }


def _complementarity_score(
    *,
    n_peaks: int,
    similar: bool,
    discrete: bool,
    n_strong: int,
    n_seq: int,
) -> float:
    if n_peaks < 1:
        return 0.0
    base = min(1.0, 0.25 * n_peaks)
    if discrete:
        base = max(base, 0.7)
    if similar:
        base = min(1.0, base + 0.15)
    if n_strong >= 2 and n_seq >= 2:
        base = min(1.0, base + 0.1)
    return base
