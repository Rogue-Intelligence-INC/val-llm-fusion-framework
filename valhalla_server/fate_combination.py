"""Question-conditioned combination of exported Fate signals for evidence readout."""

from itertools import combinations
import math

from valhalla_server.fate_field import finite, fragment_signal_id, observe, pair_force
from valhalla_server.fate_field_grasp import graph_links


VERSION = "fate-signal-combination-v1"
TOP_FIELDS = 6
FIELD_WEIGHT = 0.50
LINK_WEIGHT = 0.15
FORCE_WEIGHT = 0.15


def fragments(session):
    return session.get("fragments") or (session.get("snapshot") or {}).get("fragments") or []


def isolated_source_signal(session):
    """Identity of a native one-line patch, independent of its document position."""
    patches = [f for f in fragments(session)
               if f.get("line_start") == f.get("line_end") == 0 and f.get("patch_vector")]
    if len(patches) != 1 or not all(map(finite, patches[0]["patch_vector"])):
        raise ValueError("The native engine did not export one finite patch for this line")
    return fragment_signal_id(patches[0])


def _carrier_signals(row, session, *, edges):
    signals = [f for f in observe(row, session)["fragments"]
               if f["native_activation"] > 0 and len(f.get("nodes", ())) >= 2]
    if not signals:
        return []
    raw = {(fragment_signal_id(f), f.get("line_start"), f.get("line_end")): f for f in fragments(session)}
    max_field = max(node["field_strength"] for f in signals for node in f["nodes"])
    max_activation = max(f["native_activation"] for f in signals)
    carriers = []
    for f in signals:
        nodes = f["nodes"][:TOP_FIELDS]
        ids = {node["signal_id"] for node in nodes}
        data = raw.get((f["signal_id"], f["line_start"], f["line_end"]), {})
        pairs = list(combinations(nodes, 2))
        links, _ = graph_links(data, ids) if edges else ({}, {})
        forces = [force for a, b in pairs if finite(force := pair_force(a, b, f["neutral_root"])[0])] if edges else []
        absolute_force = math.fsum(map(abs, forces))
        activation = f["native_activation"] / max_activation
        carriers.append({"carrier_signal_id": f["signal_id"], "line_start": f["line_start"], "line_end": f["line_end"],
                         "signal_ids": sorted(ids), "activation": activation,
                         "field": math.fsum(node["field_strength"] / max_field for node in nodes) / len(nodes),
                         "association": math.fsum(min(1., strength) for strength in links.values()) / len(pairs),
                         "interaction": math.fsum(forces) / absolute_force if absolute_force else 0.,
                         "positive_interactions": sum(force > 0 for force in forces),
                         "negative_interactions": sum(force < 0 for force in forces)})
    return carriers


def resolve_combination(row, corpus, session, *, source_signals=None, edges=True):
    """Native candidate response × (field + linkage + signed interaction support).

    Candidate offsets are only used to join/cite the source. No question/answer
    text rules or source-version parsing. Fragment-range binding remains coarse.
    """
    grasp = row.get("fate_grasp") or {}
    indices = grasp.get("candidate_indices") or []
    scores = grasp.get("candidate_scores") or []
    required = grasp.get("alg_delta_rel")
    start = {"policy": VERSION, "source_index": None, "candidates": [],
             "measurement": "reconstructed_exported_fragment_state", "line_binding": "native_fragment_range",
             "mode": "signal_combination_abstain", "reason": "missing_native_candidates_or_margin",
             "native_required_margin": required, "edges_enabled": edges, "absolute_score_is_probability": False}
    if len(indices) != len(scores) or not finite(required) or required < 0:
        return start
    carriers = _carrier_signals(row, session, edges=edges)
    candidates = {}
    source_signals = source_signals if source_signals is not None else {}
    for index, response in zip(indices, scores):
        if type(index) is not int or not 0 <= index < len(corpus) or not finite(response) or response <= 0:
            continue
        support = [f for f in carriers if type(f["line_start"]) is int and type(f["line_end"]) is int
                   and f["line_start"] <= index <= f["line_end"]]
        # Do not count the same shared patterns as additional votes when a block is repeated.
        unique = {}
        for item in support:
            key = tuple(item["signal_ids"])
            if key not in unique or item["activation"] > unique[key]["activation"]:
                unique[key] = item
        support = list(unique.values())
        boost = math.fsum(f["activation"] * (FIELD_WEIGHT * f["field"] + LINK_WEIGHT * f["association"]
                                               + FORCE_WEIGHT * f["interaction"]) for f in support) / max(1, len(support))
        identifier = source_signals.get(index)
        candidate = {"source_index": index, "source_signal_id": identifier, "native_response": response,
                     "combined_score": response * (1. + boost), "signals": support}
        # Repetitions of an identical source are one candidate. An unlabelled
        # source falls back to value equivalence, never to its line number.
        identity = (identifier, corpus[index])
        if identity not in candidates or candidate["combined_score"] > candidates[identity]["combined_score"]:
            candidates[identity] = candidate
    ranked = sorted(candidates.values(), key=lambda c: (-c["combined_score"], c["source_signal_id"] or "",
                                                       corpus[c["source_index"]]))
    if not ranked:
        return start
    best = ranked[0]
    margin = (best["combined_score"] - ranked[1]["combined_score"]) / best["combined_score"] if len(ranked) > 1 else 1.
    passed = bool(best["signals"]) and margin > 0 and margin >= required
    return {**start, "mode": "signal_combination_answer" if passed else start["mode"],
            "source_index": best["source_index"] if passed else None,
            "answer": corpus[best["source_index"]] if passed else None,
            "reason": "combined_signals_separated" if passed else "missing_signal_support_or_separation",
            "relative_margin": margin, "candidate_count": len(ranked), "candidates": ranked[:4]}
