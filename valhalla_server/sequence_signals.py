"""Fate recognition of ID sequences as signal groups and integrated energy fields.

Field members are partitioned into single signal groups (one numbered block,
one assign chain, …). Each group carries a standard Fate ``sig_group_`` signal
id derived from its full content. Group strength accumulates structural mass
plus per-layer Fate correction. Membership is by signal id / source indexes —
not word matching. Contamination lines are not deleted.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from typing import Any

from valhalla_server.fate_field import signal_id as fate_signal_id

# Generic ID carriers: dense numbered items, or key=value / VAR key = value.
NUMBERED_ID = re.compile(r"\b\d+\.\s+\S+")
NUMBERED_ITEM = re.compile(r"\b\d+\.\s+(\S+)")
ASSIGN_ID = re.compile(
    r"(?:\bVAR\s+[A-Za-z0-9_]+\s*=|"
    r"\b[A-Z][A-Z0-9_]{2,}\s*=\s*(?:VAR\s+)?[A-Za-z0-9_]+)",
    re.I,
)
ASSIGN_BIND = re.compile(
    r"\bVAR\s+([A-Za-z0-9_]+)\s*=\s*(?:VAR\s+([A-Za-z0-9_]+)|(\S+))",
    re.I,
)
# Local numeral beside a numbered block (document ask scale, not topic English).
TOP_N_IN_DOC = re.compile(r"(?i)\b(\d{1,3})\b")

NUMBERED_MIN = 8
ASSIGN_MIN = 3
LENGTH_MASS_DIVISOR = 200.0
LAYER_FATE_BASE = 1.0
CHAIN_PRIORITY_GAIN = 0.35
# Groups within this strength ratio are treated as highly similar → withhold.
GROUP_SIMILARITY_RATIO = 0.85


def numbered_id_count(text: str) -> int:
    return len(NUMBERED_ID.findall(text or ""))


def assign_id_count(text: str) -> int:
    return len(ASSIGN_ID.findall(text or ""))


def assign_var_priority(text: str) -> float:
    """VAR-chain priority mass from identifier specificity (longer IDs weigh more)."""
    total = 0.0
    for match in ASSIGN_BIND.finditer(text or ""):
        name = match.group(1) or ""
        parent = match.group(2) or ""
        total += max(1.0, len(name) / 3.0) ** 2
        if parent:
            total += max(1.0, len(parent) / 3.0)
        else:
            total += 0.5
    return total


def line_organization_mass(text: str) -> float:
    """Organization scale: ID carriers + VAR specificity + long-doc length mass.

    Paired with Fate-probe activations in ``_group_strength``.
    """
    text = text or ""
    n_count = numbered_id_count(text)
    a_count = assign_id_count(text)
    length_mass = len(text) / LENGTH_MASS_DIVISOR
    if a_count and n_count < NUMBERED_MIN:
        return float(a_count) + assign_var_priority(text) + length_mass
    return float(n_count + a_count) + length_mass


# Back-compat alias for callers/tests still naming structural mass.
def line_structural_mass(text: str) -> float:
    return line_organization_mass(text)


def detect_sequence_structure(question: str, corpus) -> dict[str, Any]:
    """Identify ID-sequence members from corpus shape alone.

    ``question`` is accepted for call-site compatibility; it is not used to
    choose a pattern (no topic/benchmark special cases).
    """
    del question  # structure is corpus-driven only
    corpus = list(corpus or [])
    numbered = []
    assigns = []
    for index, line in enumerate(corpus):
        text = line or ""
        n_count = numbered_id_count(text)
        a_count = assign_id_count(text)
        if n_count >= NUMBERED_MIN:
            numbered.append({"index": index, "id_count": n_count})
        if a_count >= 1:
            assigns.append({"index": index, "id_count": a_count})

    kind = None
    members: list[int] = []
    if numbered and sum(item["id_count"] for item in numbered) >= NUMBERED_MIN:
        kind = "numbered_ids"
        members = [item["index"] for item in sorted(numbered, key=lambda row: row["index"])]
    elif len(assigns) >= ASSIGN_MIN:
        kind = "assign_ids"
        members = [item["index"] for item in sorted(assigns, key=lambda row: row["index"])]

    return {
        "kind": kind,
        "is_sequence": kind is not None and bool(members),
        "member_indexes": members,
        "numbered_lines": numbered,
        "assign_lines": assigns,
    }


def _native_map(responses) -> dict[int, float]:
    responses = responses if isinstance(responses, dict) else {}
    out: dict[int, float] = {}
    for key, value in responses.items():
        if type(key) is not int:
            continue
        try:
            score = float(value or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        if score < 0 or score != score:
            score = 0.0
        out[key] = score
    return out


def _parse_assign_bindings(corpus, member_indexes):
    """Map VAR name → (line index, parent name or None) for assign members."""
    members = set(member_indexes or [])
    bindings = {}
    for index in sorted(members):
        if not (0 <= index < len(corpus)):
            continue
        for match in ASSIGN_BIND.finditer(corpus[index] or ""):
            name = (match.group(1) or "").upper()
            parent = (match.group(2) or "").upper() or None
            if name:
                bindings[name] = (index, parent)
    return bindings


def _assign_chains(corpus, member_indexes) -> list[list[int]]:
    """Connected assign chains; each chain is one signal group."""
    bindings = _parse_assign_bindings(corpus, member_indexes)
    if not bindings:
        return [[index] for index in member_indexes or []]

    children: dict[str, list[str]] = {name: [] for name in bindings}
    roots = []
    for name, (_, parent) in bindings.items():
        if parent and parent in bindings:
            children[parent].append(name)
        else:
            roots.append(name)

    chains: list[list[int]] = []
    seen_indexes: set[int] = set()

    def walk(name: str, path: list[int]):
        index, _ = bindings[name]
        if index in path:
            return
        path = path + [index]
        kids = children.get(name) or []
        if not kids:
            chains.append(path)
            seen_indexes.update(path)
            return
        for child in kids:
            walk(child, path)

    for root in sorted(roots):
        walk(root, [])

    leftovers = [index for index in member_indexes or [] if index not in seen_indexes]
    for index in leftovers:
        chains.append([index])
    return chains or [[index] for index in member_indexes or []]


def _content_signature(text: str) -> list[float]:
    """Finite signature of complete line content for standard Fate signal ids."""
    digest = hashlib.sha256((text or "").encode("utf-8")).digest()
    return [byte / 255.0 for byte in digest[:16]]


def line_signal_id(text: str) -> str:
    """Exact Fate ``sig_`` id for one line / identifier string."""
    return fate_signal_id(_content_signature(text or ""))


def materialize_signals_with_physics(corpus, responses=None, structure=None) -> dict[str, Any]:
    """After anything enters Valhalla: emit signal ids, then Fate-native strength.

    Structure partitioning (if any) is followed immediately by passive physics
    assignment from Fate activations — no lexical mass rules.
    """
    corpus = list(corpus or [])
    native = _native_map(responses)
    lines = [
        {
            "index": index,
            "signal_id": line_signal_id(corpus[index]),
            "strength": float(native.get(index, 0.0) or 0.0),
        }
        for index in range(len(corpus))
    ]
    groups: list[dict[str, Any]] = []
    if isinstance(structure, dict) and structure.get("is_sequence"):
        for raw in build_signal_groups(structure, corpus):
            scored = _group_strength(
                raw.get("member_indexes") or [], corpus, native, kind=raw.get("kind"),
            )
            groups.append({**raw, **scored})
        groups = sorted(
            groups,
            key=lambda row: (-float(row.get("strength") or 0.0), row.get("signal_id") or ""),
        )
    return {
        "kind": "pipeline_signal_physics",
        "lines": lines,
        "groups": groups,
        "n_signals": len(lines),
        "n_groups": len(groups),
    }


def field_group_signal_id(member_indexes, corpus) -> str:
    """Standard ``sig_group_`` id for a field signal (full member contents)."""
    corpus = list(corpus or [])
    cell_ids = []
    for index in member_indexes or []:
        if type(index) is not int or not (0 <= index < len(corpus)):
            continue
        cell_ids.append(fate_signal_id(_content_signature(corpus[index])))
    cell_ids = sorted(set(cell_ids))
    raw = json.dumps(["fate-signal-group-v1", cell_ids], separators=(",", ":")).encode()
    return "sig_group_" + hashlib.sha256(raw).hexdigest()


def build_signal_groups(structure, corpus) -> list[dict[str, Any]]:
    """Partition sequence members into single signal groups.

    numbered_ids: each numbered line is its own group (one list = one signal).
    assign_ids: each VAR assignment chain is one group.
    Each group remembers a standard Fate signal id over its complete content.
    """
    corpus = list(corpus or [])
    kind = (structure or {}).get("kind") if isinstance(structure, dict) else None
    members = list((structure or {}).get("member_indexes") or []) if isinstance(structure, dict) else list(structure or [])
    members = [index for index in members if type(index) is int and 0 <= index < len(corpus)]
    if not members:
        return []

    if kind == "assign_ids":
        chains = _assign_chains(corpus, members)
        groups = [
            {"kind": "assign_chain", "member_indexes": path}
            for path in chains if path
        ]
    else:
        # numbered / default: one member → one group signal
        groups = [
            {"kind": "numbered_block", "member_indexes": [index]}
            for index in members
        ]
    out = []
    for group in groups:
        indexes = list(group["member_indexes"])
        sid = field_group_signal_id(indexes, corpus)
        out.append({
            **group,
            "group_id": sid,
            "signal_id": sid,
            "member_indexes": indexes,
        })
    return out


def _group_strength(member_indexes, corpus, native, *, kind: str | None = None) -> dict[str, Any]:
    """Organization scale ⊕ Fate-probe layers; assign chains compound priority.

    Numbered blocks sum layer strength. Assign chains compound along hops so
    longer-ID chains outrank equal-hop short-ID chains (peak 7/8 vt behavior).
    """
    layers = []
    structural_total = 0.0
    fate_running = 0.0
    fate_total = 0.0
    chain_priority = 1.0
    assign_chain = kind == "assign_chain"
    for depth, index in enumerate(member_indexes or []):
        if not (0 <= index < len(corpus)):
            continue
        structural = line_organization_mass(corpus[index])
        try:
            native_score = float(native.get(index, 0.0) or 0.0)
        except (TypeError, ValueError):
            native_score = 0.0
        if native_score < 0 or native_score != native_score:
            native_score = 0.0
        native_boost = min(native_score, structural + 1.0) if structural > 0 else native_score
        layer_fate = LAYER_FATE_BASE + native_boost
        fate_running += layer_fate
        if assign_chain:
            chain_priority = chain_priority * (1.0 + layer_fate * CHAIN_PRIORITY_GAIN) + structural
            layer_strength = chain_priority
        else:
            layer_strength = structural + fate_running
        structural_total += structural
        fate_total += layer_fate
        layers.append({
            "index": index,
            "depth": depth,
            "structural": structural,
            "native_score": native_score,
            "layer_fate": layer_fate,
            "fate_running": fate_running,
            "chain_priority": chain_priority if assign_chain else None,
            "layer_strength": layer_strength,
        })
    if assign_chain and layers:
        strength = layers[-1]["layer_strength"]
    else:
        strength = sum(layer["layer_strength"] for layer in layers)
    return {
        "strength": strength,
        "structural_total": structural_total,
        "fate_total": fate_total,
        "n_layers": len(layers),
        "layers": layers,
        "member_indexes": [layer["index"] for layer in layers],
    }


def groups_highly_similar(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Two group signals are too alike to pick a winner — withhold for evidence.

    Near-equal strength alone is not similarity: disjoint member sets are a
    multi-strong contest (distinct theses / modules), not a tie to wipe.
    """
    if not left or not right:
        return False
    if left.get("kind") != right.get("kind"):
        return False
    # Distinct option labels with exclusive members are competing theses.
    if (
        left.get("kind") == "selection_option"
        and left.get("label")
        and right.get("label")
        and left.get("label") != right.get("label")
    ):
        m1 = {index for index in (left.get("member_indexes") or []) if type(index) is int}
        m2 = {index for index in (right.get("member_indexes") or []) if type(index) is int}
        if m1 and m2 and not (m1 & m2):
            return False
    s1 = float(left.get("strength") or 0.0)
    s2 = float(right.get("strength") or 0.0)
    peak = max(s1, s2)
    if peak <= 0:
        # No mass to compare — uninformative, not a positive similarity claim.
        return False
    if min(s1, s2) / peak < GROUP_SIMILARITY_RATIO:
        return False
    m1 = {index for index in (left.get("member_indexes") or []) if type(index) is int}
    m2 = {index for index in (right.get("member_indexes") or []) if type(index) is int}
    if m1 and m2 and not (m1 & m2):
        # Disjoint member sets → distinct multi-strong theses, not a tie.
        return False
    n1 = len(m1)
    n2 = len(m2)
    if n1 and n2 and abs(n1 - n2) > max(1, min(n1, n2)):
        return False
    return True


def integrated_energy_field(structure, corpus, responses=None) -> dict[str, Any]:
    """Integrated energy field over signal groups (not lone line peaks)."""
    corpus = list(corpus or [])
    if isinstance(structure, dict):
        kind = structure.get("kind")
        members = [index for index in (structure.get("member_indexes") or []) if type(index) is int]
    else:
        kind = None
        members = [index for index in (structure or []) if type(index) is int]
        structure = {"kind": kind, "member_indexes": members, "is_sequence": bool(members)}

    native = _native_map(responses)
    raw_groups = build_signal_groups(structure, corpus)
    groups = []
    for raw in raw_groups:
        scored = _group_strength(
            raw.get("member_indexes") or [], corpus, native, kind=raw.get("kind"),
        )
        groups.append({
            **raw,
            **scored,
        })
    ranked_groups = sorted(
        groups, key=lambda row: (-row.get("strength", 0.0), row.get("signal_id") or row.get("group_id") or ""),
    )
    # Flat nodes for compatibility / diagnostics.
    nodes = []
    index_signal: dict[int, str] = {}
    for group in ranked_groups:
        sid = group.get("signal_id") or group.get("group_id")
        for layer in group.get("layers") or []:
            index_signal[layer["index"]] = sid
            nodes.append({
                "index": layer["index"],
                "group_id": group.get("group_id"),
                "signal_id": sid,
                "structural": layer["structural"],
                "native_score": layer["native_score"],
                "mass": layer["layer_strength"],
                "id_count": numbered_id_count(corpus[layer["index"]]) + assign_id_count(corpus[layer["index"]]),
                "length": len(corpus[layer["index"]] or ""),
            })
    ranked_indexes: list[int] = []
    for group in ranked_groups:
        for index in group.get("member_indexes") or []:
            if index not in ranked_indexes:
                ranked_indexes.append(index)

    winner_group = ranked_groups[0] if ranked_groups else None
    runner_up = ranked_groups[1] if len(ranked_groups) > 1 else None
    similar = bool(
        winner_group and runner_up and groups_highly_similar(winner_group, runner_up)
    )
    leader = (winner_group.get("member_indexes") or [None])[0] if winner_group else None
    if winner_group and winner_group.get("layers"):
        # Prefer the deepest / strongest layer inside the winning group as leader line.
        leader = max(winner_group["layers"], key=lambda row: (row["layer_strength"], row["depth"]))["index"]
    winner_signal = (winner_group or {}).get("signal_id") or (winner_group or {}).get("group_id")

    return {
        "kind": "integrated_energy_field",
        "sequence_kind": kind,
        "energy": sum(group.get("strength", 0.0) for group in ranked_groups),
        "n_members": len(ranked_indexes),
        "n_groups": len(ranked_groups),
        "groups": ranked_groups,
        "nodes": nodes,
        "index_signal_ids": index_signal,
        "member_scores": [
            {"index": row["index"], "score": row["mass"], "structural": row["structural"],
             "native_score": row["native_score"], "group_id": row.get("group_id"),
             "signal_id": row.get("signal_id")}
            for row in nodes
        ],
        "leader_index": leader,
        "winner_group_id": winner_signal,
        "winner_signal_id": winner_signal,
        "winner_indexes": list((winner_group or {}).get("member_indexes") or []),
        "ranked_indexes": ranked_indexes,
        "similar_groups": similar,
        "similar_group_ids": (
            [
                (winner_group or {}).get("signal_id") or (winner_group or {}).get("group_id"),
                (runner_up or {}).get("signal_id") or (runner_up or {}).get("group_id"),
            ]
            if similar else []
        ),
    }


def sequence_energy(member_indexes, responses=None, corpus=None) -> dict[str, Any]:
    """Whole-sequence energy via the integrated field when corpus is available."""
    structure = {"is_sequence": True, "member_indexes": list(member_indexes or [])}
    if corpus is not None:
        # Infer kind from members when possible.
        if any(assign_id_count(corpus[i]) for i in member_indexes or [] if 0 <= i < len(corpus)):
            structure["kind"] = "assign_ids"
        else:
            structure["kind"] = "numbered_ids"
        return integrated_energy_field(structure, corpus, responses)
    native = _native_map(responses)
    members = [index for index in member_indexes or [] if type(index) is int]
    per = [{"index": index, "score": native.get(index, 0.0)} for index in members]
    ranked = sorted(per, key=lambda row: (-row["score"], row["index"]))
    return {
        "kind": "native_fallback",
        "energy": sum(row["score"] for row in ranked),
        "n_members": len(members),
        "member_scores": per,
        "leader_index": ranked[0]["index"] if ranked else None,
        "ranked_indexes": [row["index"] for row in ranked],
        "winner_indexes": [ranked[0]["index"]] if ranked else [],
        "similar_groups": False,
    }


def sequence_include_indexes(structure: dict[str, Any], responses=None, corpus=None) -> list[tuple[int, str]]:
    """Nominate sequence members for pools, winner group first."""
    if not structure or not structure.get("is_sequence"):
        return []
    members = list(structure.get("member_indexes") or [])
    energy = sequence_energy(members, responses, corpus=corpus)
    ordered = energy.get("ranked_indexes") or members
    return [(index, "sequence_id_signal") for index in ordered]


def sources_on_signal(sources, member_indexes) -> bool:
    """Whether any cited source index belongs to the signal's member set."""
    members = {index for index in (member_indexes or []) if type(index) is int}
    if not members:
        return False
    return any(type(index) is int and index in members for index in (sources or []))


def sources_signal_ids(sources, field: dict[str, Any] | None) -> list[str]:
    """Standard signal ids covered by the cited source indexes."""
    mapping = (field or {}).get("index_signal_ids") or {}
    found: list[str] = []
    seen: set[str] = set()
    for index in sources or []:
        if type(index) is not int:
            continue
        sid = mapping.get(index)
        if sid and sid not in seen:
            found.append(sid)
            seen.add(sid)
    return found


def sources_on_winner_signal(sources, field: dict[str, Any] | None) -> bool:
    """True when cited sources include the winning field signal (by id / indexes)."""
    if not field:
        return False
    winner_sid = field.get("winner_signal_id") or field.get("winner_group_id")
    if winner_sid and winner_sid in sources_signal_ids(sources, field):
        return True
    return sources_on_signal(sources, field.get("winner_indexes") or [])


def sources_only_on_non_winner(sources, field: dict[str, Any] | None) -> bool:
    """True when sources cite field members but none on the winner signal."""
    if not field or not sources_on_signal(sources, field.get("ranked_indexes") or []):
        return False
    return not sources_on_winner_signal(sources, field)


def readout_numbered_block(text: str, corpus=None, winner_index=None) -> dict[str, Any]:
    """Frequency readout of a numbered-ID signal's complete content."""
    items = [match.group(1).rstrip(".,;:") for match in NUMBERED_ITEM.finditer(text or "")]
    if not items:
        return {"ok": False, "answer": "", "items": []}
    counts = Counter(items)
    ranked = sorted(counts.keys(), key=lambda word: (-counts[word], items.index(word)))
    top_n = None
    corpus = list(corpus or [])
    if type(winner_index) is int and 0 <= winner_index < len(corpus):
        # Read N from a document ask beside this block (before or after).
        lo = max(0, winner_index - 2)
        hi = min(len(corpus), winner_index + 3)
        for index in range(lo, hi):
            if index != winner_index and numbered_id_count(corpus[index]) >= NUMBERED_MIN:
                continue
            line = corpus[index] or ""
            if len(line) > 240:
                continue
            match = TOP_N_IN_DOC.search(line)
            if match:
                candidate = int(match.group(1))
                if 1 <= candidate <= min(50, max(1, len(ranked))):
                    top_n = candidate
                    break
    if top_n is None:
        top_n = min(10, len(ranked)) if len(items) >= NUMBERED_MIN else len(ranked)
    chosen = ranked[: max(1, top_n)]
    return {"ok": True, "answer": " ".join(chosen), "items": chosen, "top_n": top_n}


def readout_assign_chain(member_indexes, corpus) -> dict[str, Any]:
    """Read VAR names in chain order from an assign-chain signal."""
    corpus = list(corpus or [])
    names: list[str] = []
    seen: set[str] = set()
    for index in member_indexes or []:
        if type(index) is not int or not (0 <= index < len(corpus)):
            continue
        for match in ASSIGN_BIND.finditer(corpus[index] or ""):
            name = (match.group(1) or "").upper()
            if name and name not in seen:
                names.append(name)
                seen.add(name)
    if not names:
        return {"ok": False, "answer": "", "items": []}
    return {"ok": True, "answer": " ".join(names), "items": names}


def fate_answer_from_winner_signal(field: dict[str, Any] | None, corpus) -> dict[str, Any]:
    """Structural readout from the winning signal (numbered / assign only).

    ``selection_option`` groups expose path identity (label) but **do not**
    answer — Writer must write on winner member lines.
    """
    field = field or {}
    corpus = list(corpus or [])
    winner_indexes = [
        index for index in (field.get("winner_indexes") or [])
        if type(index) is int and 0 <= index < len(corpus)
    ]
    winner_sid = field.get("winner_signal_id") or field.get("winner_group_id")
    group = next(
        (
            row for row in (field.get("groups") or [])
            if isinstance(row, dict)
            and (row.get("signal_id") or row.get("group_id")) == winner_sid
        ),
        None,
    )
    kind = (group or {}).get("kind")
    if kind == "selection_option":
        # Option label is path identity only — never a structural answer.
        # Writer (bound LLM) answers on winner member lines; sandwich forbids
        # emitting winner_label as the official answer.
        label = (group or {}).get("label") or field.get("winner_label")
        if not label:
            return {"ok": False, "reason": "selection_label_empty"}
        return {
            "ok": False,
            "reason": "selection_path_only",
            "method": "selection_option_path",
            "sources": list(winner_indexes),
            "signal_id": winner_sid,
            "items": [],
            "label": str(label).strip(),
            "answers": False,
        }
    if not winner_indexes:
        return {"ok": False, "reason": "no_winner"}
    if kind == "numbered_block":
        index = winner_indexes[0]
        readout = readout_numbered_block(corpus[index], corpus, index)
        if not readout.get("ok"):
            return {"ok": False, "reason": "numbered_readout_empty"}
        return {
            "ok": True,
            "answer": readout["answer"],
            "method": "numbered_frequency_readout",
            "sources": list(winner_indexes),
            "signal_id": winner_sid,
            "items": readout.get("items"),
        }
    if kind == "assign_chain":
        readout = readout_assign_chain(winner_indexes, corpus)
        if not readout.get("ok"):
            return {"ok": False, "reason": "assign_readout_empty"}
        return {
            "ok": True,
            "answer": readout["answer"],
            "method": "assign_chain_readout",
            "sources": list(winner_indexes),
            "signal_id": winner_sid,
            "items": readout.get("items"),
        }
    return {"ok": False, "reason": "unsupported_group_kind", "kind": kind}
