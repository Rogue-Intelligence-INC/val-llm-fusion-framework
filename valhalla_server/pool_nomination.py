"""Write-pool nomination: probe ⊕ Valhalla module signals (one pool).

Probe scores remain a quality channel. Corpus is partitioned into signal
modules (``sig_group_``) by structural headers — not by probe-dark spans.
Each module enters the same write pool. Module energy and path membership
are pure structural contrasts (no hand-tuned floors, gains, or caps).
Dark-zone rescue is intentionally absent.
"""
from __future__ import annotations

from collections import Counter
from math import log1p
from typing import Any

from valhalla_server.multi_strength import multi_strength_indexes
from valhalla_server.sequence_signals import (
    detect_sequence_structure,
    field_group_signal_id,
    line_organization_mass,
    line_signal_id,
    sequence_include_indexes,
)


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


def detect_signal_modules(corpus) -> list[tuple[int, int]]:
    """Split corpus into modules at repeated structural headers.

    Multi-document dumps often restart with the same header line
    (e.g. ``Analysis of legal article``). Headers are the *rarest*
    repeated lines — body spam that repeats many times is not a header.
    Relative frequency only; no fixed char/gap knobs. Without repeated
    headers, one module.
    """
    corpus = list(corpus or [])
    n = len(corpus)
    if n == 0:
        return []
    keys = [(line or "").strip().casefold() for line in corpus]
    counts = Counter(key for key in keys if key)
    repeated = [count for count in counts.values() if count >= 2]
    if not repeated:
        return [(0, n - 1)]
    # Rarest repetition pattern → structural header (once per module).
    header_freq = min(repeated)
    header_keys = {key for key, count in counts.items() if count == header_freq}
    starts = [0]
    for index in range(1, n):
        key = keys[index]
        if key in header_keys and index > starts[-1] + 1:
            starts.append(index)
    spans: list[tuple[int, int]] = []
    for offset, start in enumerate(starts):
        end = starts[offset + 1] - 1 if offset + 1 < len(starts) else n - 1
        if end >= start:
            spans.append((start, end))
    return spans or [(0, n - 1)]


def structure_complexity_energy(
    span: tuple[int, int],
    corpus,
    native: dict[int, float],
) -> dict[str, float]:
    """Module energy: completeness × weak_link (structural ratios only)."""
    start, end = span
    if not corpus or start > end:
        return {
            "energy": 0.0,
            "completeness": 0.0,
            "connection": 0.0,
            "weak_link": 1.0,
            "n_members": 0.0,
            "n_probe": 0.0,
            "probe_sum": 0.0,
        }
    end = min(end, len(corpus) - 1)
    start = max(0, start)
    n = end - start + 1
    n_probe = 0
    probe_sum = 0.0
    for index in range(start, end + 1):
        score = float(native.get(index, 0.0) or 0.0)
        if score > 0:
            n_probe += 1
            probe_sum += score
    connection = min(1.0, n_probe / n)
    weak_link = 1.0 - connection
    completeness = float(n) + log1p(n)
    energy = completeness * weak_link
    return {
        "energy": float(energy),
        "completeness": float(completeness),
        "connection": float(connection),
        "weak_link": float(weak_link),
        "n_members": float(n),
        "n_probe": float(n_probe),
        "probe_sum": float(probe_sum),
    }


def _line_probe(index: int, native: dict[int, float] | None) -> float:
    native = native or {}
    try:
        probe = float(native.get(index, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if probe < 0 or probe != probe:
        return 0.0
    return probe


def line_signal_energy(index: int, corpus, native: dict[int, float] | None = None) -> float:
    """Scalar view of probe ⊕ org (additive). Path ranking uses lexicographic order."""
    probe = _line_probe(index, native)
    org = line_organization_mass(corpus[index] if 0 <= index < len(corpus) else "")
    return probe + float(org)


def _module_path_indexes(
    span: tuple[int, int],
    corpus,
    *,
    native: dict[int, float] | None = None,
    region_energy: float = 0.0,
) -> list[int]:
    """Path = probe-lit lines ∪ lines at/above mean organization mass in module.

    Ordered lexicographically: probe first, then organization mass. No fixed
    rep count or energy/N scale.
    """
    del region_energy
    start, end = span
    if start > end or not corpus:
        return []
    end = min(end, len(corpus) - 1)
    start = max(0, start)
    native = native or {}
    indexes = list(range(start, end + 1))
    orgs = {
        index: float(line_organization_mass(corpus[index] if index < len(corpus) else ""))
        for index in indexes
    }
    mean_org = sum(orgs.values()) / len(orgs) if orgs else 0.0
    chosen = {
        index for index in indexes
        if _line_probe(index, native) > 0 or (mean_org > 0 and orgs[index] >= mean_org)
    }
    if not chosen:
        chosen = set(indexes)
    return sorted(
        chosen,
        key=lambda index: (-_line_probe(index, native), -orgs[index], index),
    )


def energy_path_indexes(
    span: tuple[int, int],
    corpus,
    *,
    native: dict[int, float] | None = None,
    region_energy: float = 0.0,
) -> list[int]:
    return _module_path_indexes(span, corpus, native=native, region_energy=region_energy)


def refresh_region_probe_energy(
    question: str,
    corpus,
    span: tuple[int, int],
    *,
    prior_native: dict[int, float] | None = None,
) -> dict[int, float]:
    """Re-score one module with Fate probe for in-module signal energy."""
    start, end = span
    merged = dict(prior_native or {})
    if start > end or not corpus:
        return merged
    end = min(end, len(corpus) - 1)
    start = max(0, start)
    subset = list(corpus[start: end + 1])
    try:
        from valhalla_server.bound_fate import score_lines
        from valhalla_server import model_binding

        if model_binding.resolve() is None:
            return merged
        scores, _traces = score_lines(question, subset)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return merged
    for local_i, score in (scores or {}).items():
        if type(local_i) is not int:
            continue
        abs_i = start + local_i
        try:
            value = float(score)
        except (TypeError, ValueError):
            continue
        if value > 0 and value == value:
            merged[abs_i] = max(value, float(merged.get(abs_i, 0.0) or 0.0))
    return merged


def build_module_energy_field(corpus, responses=None) -> dict[str, Any]:
    """One ``sig_group_`` module per structural partition; score module energy."""
    corpus = list(corpus or [])
    native = _native_map(responses)
    modules = detect_signal_modules(corpus)
    regions: list[dict[str, Any]] = []
    for span in modules:
        members = list(range(span[0], span[1] + 1))
        metrics = structure_complexity_energy(span, corpus, native)
        regions.append({
            "kind": "signal_module",
            "span": span,
            "member_indexes": members,
            "signal_id": field_group_signal_id(members, corpus),
            **metrics,
        })
    ranked = sorted(
        regions,
        key=lambda row: (
            -float(row.get("energy") or 0.0),
            -(row.get("n_members") or 0),
            row.get("signal_id") or "",
        ),
    )
    winner = ranked[0] if ranked and float(ranked[0].get("energy") or 0.0) > 0 else None
    winner_indexes: list[int] = []
    if winner:
        winner_indexes = _module_path_indexes(
            tuple(winner["span"]), corpus,
            native=native,
            region_energy=float(winner.get("energy") or 0.0),
        )
    return {
        "kind": "module_energy_field",
        "regions": ranked,
        "n_regions": len(ranked),
        "n_modules": len(modules),
        "winner": winner,
        "winner_signal_id": (winner or {}).get("signal_id"),
        "winner_indexes": winner_indexes,
        "winner_energy": float((winner or {}).get("energy") or 0.0),
        "winner_weak_link": float((winner or {}).get("weak_link") or 0.0),
        "winner_completeness": float((winner or {}).get("completeness") or 0.0),
        "decisive": bool(winner and winner_indexes and len(modules) >= 1),
    }


# Back-compat alias used by evidence / tests during rename.
def build_structure_energy_field(corpus, responses=None) -> dict[str, Any]:
    return build_module_energy_field(corpus, responses)


def module_as_integrated_energy_field(corpus, responses=None) -> dict[str, Any] | None:
    """Project modules onto the global integrated-energy winner contract.

    Same shape as sequence ``integrated_energy_field`` so compare / apply_winner
    / integrate share one adjudication path. Returns None when <2 modules.
    """
    field = build_module_energy_field(corpus, responses)
    if (field.get("n_modules") or 0) < 2:
        return None
    winner = field.get("winner")
    if not isinstance(winner, dict):
        return None
    winner_members = list(winner.get("member_indexes") or [])
    if not winner_members:
        return None
    index_signal: dict[int, str] = {}
    ranked_indexes: list[int] = []
    nodes: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for region in field.get("regions") or []:
        sid = region.get("signal_id") or region.get("group_id")
        members = list(region.get("member_indexes") or [])
        groups.append({
            "kind": "signal_module",
            "label": None,
            "member_indexes": members,
            "signal_id": sid,
            "group_id": sid,
            "strength": float(region.get("energy") or 0.0),
            "span": region.get("span"),
            "weak_link": region.get("weak_link"),
            "completeness": region.get("completeness"),
        })
        for index in members:
            if type(index) is not int:
                continue
            index_signal[index] = sid
            if index not in ranked_indexes:
                ranked_indexes.append(index)
            nodes.append({
                "index": index,
                "group_id": sid,
                "signal_id": sid,
                "mass": float(region.get("energy") or 0.0),
                "structural": float(region.get("completeness") or 0.0),
                "native_score": 0.0,
            })
    winner_sid = winner.get("signal_id") or winner.get("group_id")
    return {
        "kind": "integrated_energy_field",
        "sequence_kind": "signal_modules",
        "energy": float(field.get("winner_energy") or 0.0),
        "n_members": len(ranked_indexes),
        "n_groups": int(field.get("n_modules") or len(groups)),
        "groups": groups,
        "nodes": nodes,
        "index_signal_ids": index_signal,
        "member_scores": [
            {
                "index": row["index"],
                "score": row["mass"],
                "structural": row["structural"],
                "native_score": row["native_score"],
                "group_id": row.get("group_id"),
                "signal_id": row.get("signal_id"),
            }
            for row in nodes
        ],
        "leader_index": winner_members[0],
        "winner_group_id": winner_sid,
        "winner_signal_id": winner_sid,
        "winner_label": None,
        "winner_indexes": winner_members,
        "ranked_indexes": ranked_indexes,
        "similar_groups": False,
        "similar_group_ids": [],
        "decisive": True,
        "module_energy": {
            "winner_energy": field.get("winner_energy"),
            "winner_weak_link": field.get("winner_weak_link"),
            "winner_completeness": field.get("winner_completeness"),
            "n_modules": field.get("n_modules"),
        },
    }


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
            out.append((index, "selection_option_signal"))
            seen.add(index)
    return out


def module_signal_indexes(
    corpus,
    responses=None,
    *,
    choice_signals: dict[str, Any] | None = None,
) -> list[tuple[int, str]]:
    """Nominate energy-ranked lines from every signal module into one pool."""
    del choice_signals  # modules are corpus-structural; choice only gates path use
    field = build_module_energy_field(corpus, responses)
    native = _native_map(responses)
    out: list[tuple[int, str]] = []
    seen: set[int] = set()
    for region in field.get("regions") or []:
        span = tuple(region.get("span") or ())
        if len(span) != 2:
            continue
        for index in _module_path_indexes(
            span, corpus,
            native=native,
            region_energy=float(region.get("energy") or 0.0),
        ):
            if index in seen:
                continue
            _ = line_signal_id(corpus[index])
            out.append((index, "module_signal"))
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
    """Single pool: probe ∪ sequence ∪ selection members ∪ module signals.

    No probe-dark channel. Modules are distinct ``sig_group_`` partitions.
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

    for index, method in module_signal_indexes(
        corpus, responses, choice_signals=choice_signals,
    ):
        add(index, method)

    for item in extra_includes or []:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            add(item[0], item[1] or "extra_include")
        elif type(item) is int:
            add(item, "extra_include")

    return out
