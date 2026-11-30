"""Fuzzy multi-signal complementarity and gravitational analysis.

Official-path Fate channel, not a scorer hook and not a test-only flag.
When the question or the signal field is ambiguous (no single sharp winner),
compare signals instead of winner-take-all: measure complementarity and
gravitational attraction, then form a joint LLM+Boost candidate.

Fate remains last authority. A jointly supported candidate may be emitted
only when verification is complete. An unverified guess is never promoted
to an answer just to look complete.
"""

from __future__ import annotations

import math
from typing import Any

from valhalla_server.choice_signals import blend_joint_scores
from valhalla_server.question_facets import facets_disabled

SHARP_GAP = 0.30
SHARP_RATIO = 1.8
SHARP_MIN = 0.65
GRAVITY_G = 1.0
GRAVITY_EPS = 1e-4
COMPLEMENT_THRESHOLD = 0.5
COMPLEMENT_INDEX_CAP = 6
FORCE_SCALE = 0.5


def signal_mass(item: dict[str, Any]) -> float:
    if item is None:
        return 0.0
    if item.get("joint") is not None:
        return max(0.0, min(1.0, float(item["joint"])))
    boost = item.get("boost")
    llm = item.get("llm")
    joint, _ = blend_joint_scores(boost, llm)
    return joint


def _normalized_entropy(masses: list[float]) -> float:
    total = sum(max(0.0, m) for m in masses)
    if total <= 0 or len(masses) < 2:
        return 0.0
    ent = 0.0
    for mass in masses:
        if mass <= 0:
            continue
        p = mass / total
        ent -= p * math.log(p, 2)
    return ent / math.log(len(masses), 2)


def detect_fuzzy_field(
    signals: list[dict[str, Any]] | dict[str, dict[str, Any]],
    *,
    thought_leading: str | None = None,
    probe_leading: str | None = None,
    is_choice: bool = False,
) -> dict[str, Any]:
    """Declare the field fuzzy when there is no single sharp winner."""
    rows = _as_rows(signals)
    ranked = sorted(rows, key=lambda item: (-signal_mass(item), str(item.get("id"))))
    masses = [signal_mass(item) for item in ranked]
    top = ranked[0] if ranked else None
    runner = ranked[1] if len(ranked) > 1 else None
    top_mass = masses[0] if masses else 0.0
    runner_mass = masses[1] if len(masses) > 1 else 0.0
    gap = top_mass - runner_mass
    ratio = (top_mass / runner_mass) if runner_mass > 0 else (float("inf") if top_mass > 0 else 0.0)
    entropy = _normalized_entropy(masses)
    reasons = []
    if thought_leading and probe_leading and thought_leading != probe_leading:
        reasons.append("thought_probe_disagree")
    if len(ranked) >= 2 and gap < SHARP_GAP:
        reasons.append("close_top_signals")
    if len(ranked) >= 2 and runner_mass > 0 and ratio < SHARP_RATIO:
        reasons.append("low_winner_ratio")
    if top_mass < SHARP_MIN and len(ranked) >= 2 and runner_mass > 0:
        reasons.append("no_sharp_peak")
    if entropy >= 0.85 and len(ranked) >= 3:
        reasons.append("high_signal_entropy")
    if is_choice and len(ranked) >= 2 and gap < SHARP_GAP:
        reasons.append("choice_field_ambiguous")
    is_fuzzy = bool(reasons)
    return {
        "is_fuzzy": is_fuzzy,
        "reasons": reasons,
        "top_id": None if not top else top.get("id"),
        "runner_up_id": None if not runner else runner.get("id"),
        "top_mass": round(top_mass, 4),
        "runner_up_mass": round(runner_mass, 4),
        "gap": round(gap, 4),
        "ratio": None if ratio == float("inf") else round(ratio, 4),
        "entropy": round(entropy, 4),
        "thought_leading": thought_leading,
        "probe_leading": probe_leading,
    }


def complementarity_score(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """How much two signals complete each other rather than compete."""
    if left.get("id") == right.get("id") and left.get("kind") == right.get("kind"):
        return {"score": 1.0, "relation": "same_signal"}
    left_opt = _option_of(left)
    right_opt = _option_of(right)
    left_idx = set(_indexes(left))
    right_idx = set(_indexes(right))
    shared = left_idx & right_idx
    if left_opt and right_opt and left_opt == right_opt:
        overlap = (len(shared) / max(len(left_idx | right_idx), 1)) if (left_idx or right_idx) else 0.4
        score = min(1.0, 0.75 + 0.25 * overlap)
        return {"score": round(score, 4), "relation": "same_option", "shared_indexes": sorted(shared)}
    if left_opt and right_opt and left_opt != right_opt:
        # Distinct options compete unless they share supporting lines (rare, weak).
        score = 0.15 if shared else 0.0
        return {"score": score, "relation": "competing_options", "shared_indexes": sorted(shared)}
    if shared:
        denom = max(len(left_idx | right_idx), 1)
        score = min(1.0, 0.5 + 0.5 * (len(shared) / denom))
        return {"score": round(score, 4), "relation": "shared_evidence", "shared_indexes": sorted(shared)}
    # Different line signals with no overlap: weak complementarity at best.
    return {"score": 0.05, "relation": "disjoint", "shared_indexes": []}


def gravity_analysis(signals: list[dict[str, Any]]) -> dict[str, Any]:
    """Signals attract compatible neighbors; a cluster can outweigh one peak."""
    rows = [dict(item) for item in _as_rows(signals)]
    for item in rows:
        item["mass"] = signal_mass(item)
    pairs = []
    attraction = {item["id"]: 0.0 for item in rows}
    for i, left in enumerate(rows):
        for right in rows[i + 1:]:
            comp = complementarity_score(left, right)
            distance = 1.0 - comp["score"]
            force = GRAVITY_G * left["mass"] * right["mass"] / (distance * distance + GRAVITY_EPS)
            # Only complementary pairs pull each other into the same basin.
            if comp["score"] >= COMPLEMENT_THRESHOLD:
                pull = FORCE_SCALE * force
                attraction[left["id"]] += pull
                attraction[right["id"]] += pull
            pairs.append({
                "left": left["id"],
                "right": right["id"],
                "complementarity": comp["score"],
                "relation": comp["relation"],
                "distance": round(distance, 4),
                "force": round(force, 4),
                "attracts": comp["score"] >= COMPLEMENT_THRESHOLD,
            })
    basins = _basins(rows, pairs)
    basin_rows = []
    for basin in basins:
        members = [item for item in rows if item["id"] in basin]
        raw = sum(item["mass"] for item in members)
        attracted = raw + sum(attraction[item["id"]] for item in members)
        basin_rows.append({
            "members": [item["id"] for item in members],
            "option": _basin_option(members),
            "raw_mass": round(raw, 4),
            "attracted_mass": round(attracted, 4),
            "evidence_indexes": _unique_indexes(members),
        })
    basin_rows.sort(key=lambda item: (-item["attracted_mass"], -item["raw_mass"], item["members"][0] if item["members"] else ""))
    raw_peak = max(rows, key=lambda item: (item["mass"], str(item["id"]))) if rows else None
    leader = basin_rows[0] if basin_rows else None
    domination_averted = bool(
        leader and raw_peak and leader["option"] and raw_peak_option(raw_peak) is not None
        and leader["option"] != raw_peak_option(raw_peak)
    )
    return {
        "pairs": pairs,
        "basins": basin_rows,
        "leading_basin": leader,
        "raw_peak_id": None if not raw_peak else raw_peak.get("id"),
        "raw_peak_option": None if not raw_peak else raw_peak_option(raw_peak),
        "joint_option": None if not leader else leader.get("option"),
        "joint_evidence_indexes": [] if not leader else list(leader.get("evidence_indexes") or []),
        "domination_averted": domination_averted,
        "attraction": {key: round(value, 4) for key, value in attraction.items()},
    }


def analyze_fuzzy_signals(
    *,
    question: str | None = None,
    choice_signals: dict[str, Any] | None = None,
    line_signals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the official fuzzy/gravity channel from joint LLM+Boost signals."""
    choice_signals = choice_signals or {}
    option_pack = choice_signals.get("option_signals") or {}
    options = list((choice_signals.get("options") or {}).get("options") or option_pack.get("options") or [])
    option_rows = _option_rows(option_pack, options)
    lines = list(line_signals if line_signals is not None else (choice_signals.get("line_signals") or []))
    line_rows = _line_rows(lines)
    # Prefer option-level comparison on selection items; always keep line masses for capture.
    field_rows = option_rows or line_rows
    field = detect_fuzzy_field(
        field_rows,
        thought_leading=option_pack.get("thought_leading"),
        probe_leading=option_pack.get("probe_leading") or (choice_signals.get("llm_probe") or {}).get("leading"),
        is_choice=bool(choice_signals.get("is_choice") or options),
    )
    gravity = gravity_analysis(field_rows) if field_rows else {
        "pairs": [], "basins": [], "leading_basin": None, "raw_peak_id": None,
        "raw_peak_option": None, "joint_option": None, "joint_evidence_indexes": [],
        "domination_averted": False, "attraction": {},
    }
    # Complement indexes: members of the leading basin plus attractive neighbors, capped.
    complement_indexes = list(gravity.get("joint_evidence_indexes") or [])
    if field["is_fuzzy"]:
        for item in sorted(line_rows, key=lambda row: -signal_mass(row)):
            idx = item.get("index")
            if type(idx) is int and idx not in complement_indexes and signal_mass(item) > 0:
                # Keep lines that complement the leading basin option or have mass.
                if not gravity.get("joint_option") or _option_of(item) in {None, gravity.get("joint_option")}:
                    complement_indexes.append(idx)
            if len(complement_indexes) >= COMPLEMENT_INDEX_CAP:
                break
    joint = {
        "option": gravity.get("joint_option") if field["is_fuzzy"] else (field.get("top_id") if option_rows else None),
        "evidence_indexes": complement_indexes[:COMPLEMENT_INDEX_CAP],
        "source": "llm_and_boost" if field_rows else "unavailable",
        "uses_gravity": bool(field["is_fuzzy"]),
    }
    if not field["is_fuzzy"] and gravity.get("raw_peak_option"):
        joint["option"] = gravity["raw_peak_option"]
        joint["uses_gravity"] = False
    return {
        "is_fuzzy": field["is_fuzzy"],
        "field": field,
        "signals": [
            {
                "id": item.get("id"),
                "kind": item.get("kind"),
                "option": _option_of(item),
                "mass": round(signal_mass(item), 4),
                "boost": item.get("boost"),
                "llm": item.get("llm"),
                "joint": item.get("joint") if item.get("joint") is not None else signal_mass(item),
                "evidence_indexes": _indexes(item),
            }
            for item in field_rows
        ],
        "complementarity": [
            {"left": pair["left"], "right": pair["right"], "score": pair["complementarity"], "relation": pair["relation"]}
            for pair in gravity.get("pairs") or []
        ],
        "gravity": gravity,
        "joint_candidate": joint,
        "complement_indexes": complement_indexes[:COMPLEMENT_INDEX_CAP],
        "question_preview": (question or "")[:160],
    }


def fuzzy_emit_reason(fuzzy: dict[str, Any] | None, verification: dict[str, Any] | None, release: dict[str, Any] | None) -> tuple[str, str | None, str | None]:
    """Fate-facing gate. Never upgrades an unverified item to an answer.

    Returns (decision, reason, answer_or_none). decision is 'answer', 'abstain',
    or 'defer' (keep the existing verified release).
    """
    verification = verification or {}
    release = release or {}
    if verification.get("decision") != "answer":
        # Temporary test switch: do not force abstain when facet verify is off.
        if facets_disabled():
            return "defer", None, None
        return "abstain", verification.get("reason") or "one_or_more_facets_unverified", None
    if not fuzzy:
        return "defer", None, None
    joint = (fuzzy.get("joint_candidate") or {})
    joint_option = joint.get("option")
    if not fuzzy.get("is_fuzzy") or not joint_option:
        return "defer", None, None
    released = (release.get("answer") or "").strip()
    if _compatible_label(joint_option, released):
        return "answer", "fuzzy_joint_verified", joint_option
    # Verified, but the gravitational joint conflicts with the released answer.
    if released and not _compatible_label(joint_option, released):
        return "abstain", "fuzzy_joint_conflicts_verified", None
    return "answer", "fuzzy_joint_verified", joint_option


# --- internals -------------------------------------------------------------


def _as_rows(signals) -> list[dict[str, Any]]:
    if not signals:
        return []
    if isinstance(signals, dict):
        rows = []
        for key, value in signals.items():
            item = dict(value or {})
            item.setdefault("id", key)
            item.setdefault("kind", "option")
            item.setdefault("option", key)
            rows.append(item)
        return rows
    rows = []
    for item in signals:
        row = dict(item)
        row.setdefault("id", row.get("option") or row.get("index") or row.get("label"))
        rows.append(row)
    return [row for row in rows if row.get("id") is not None]


def _option_rows(option_pack: dict[str, Any], options: list[str]) -> list[dict[str, Any]]:
    table = option_pack.get("signals") or {}
    labels = list(options or table.keys())
    rows = []
    for label in labels:
        item = dict(table.get(label) or {})
        item["id"] = label
        item["kind"] = "option"
        item["option"] = label
        item.setdefault("evidence_indexes", item.get("evidence_indexes") or [])
        rows.append(item)
    return rows


def _line_rows(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in lines or []:
        if type(item.get("index")) is not int:
            continue
        row = dict(item)
        row["id"] = f"line:{item['index']}"
        row["kind"] = "line"
        row.setdefault("evidence_indexes", [item["index"]])
        rows.append(row)
    return rows


def _option_of(item: dict[str, Any]) -> str | None:
    value = item.get("option") or item.get("label")
    if value is None and item.get("kind") == "option":
        value = item.get("id")
    return None if value is None else str(value)


def raw_peak_option(item: dict[str, Any] | None) -> str | None:
    return None if not item else _option_of(item)


def _indexes(item: dict[str, Any]) -> list[int]:
    out = []
    for value in item.get("evidence_indexes") or []:
        if type(value) is int:
            out.append(value)
    if type(item.get("index")) is int and item["index"] not in out:
        out.append(item["index"])
    return out


def _unique_indexes(members: list[dict[str, Any]]) -> list[int]:
    seen = []
    for item in members:
        for index in _indexes(item):
            if index not in seen:
                seen.append(index)
    return seen


def _basins(rows: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> list[set]:
    parent = {item["id"]: item["id"] for item in rows}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for pair in pairs:
        if pair.get("attracts"):
            union(pair["left"], pair["right"])
    groups: dict[Any, set] = {}
    for item in rows:
        root = find(item["id"])
        groups.setdefault(root, set()).add(item["id"])
    return list(groups.values())


def _basin_option(members: list[dict[str, Any]]) -> str | None:
    votes: dict[str, float] = {}
    for item in members:
        option = _option_of(item)
        if option:
            votes[option] = votes.get(option, 0.0) + item.get("mass", signal_mass(item))
    if not votes:
        return None
    return max(votes, key=lambda key: (votes[key], key))


def _compatible_label(joint: str, released: str) -> bool:
    if not joint:
        return False
    if not released:
        return False
    joint = str(joint).strip()
    released = str(released).strip()
    if not joint or not released:
        return False
    if joint == released:
        return True
    # Tolerate "乙、69001" vs "乙" and "(C)" vs "C".
    if joint in released or released in joint:
        return True
    stripped = released.strip("()[]（）【】 .。、:：")
    return joint == stripped
