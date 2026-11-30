"""Bind native question responses to individual source signals and bundle evidence."""

from valhalla_server.fate_field import finite


POLICY = "signal_bundle"
MAX_FACETS = 4


def parse_facets(value, question):
    if value is None:
        return (question,)
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_FACETS:
        raise ValueError("facets must be an array of 1–4 questions.")
    if any(not isinstance(facet, str) or not facet.strip() or len(facet) > 2000 for facet in value):
        raise ValueError("Each facet must be 1–2000 characters.")
    normalized = tuple(facet.strip() for facet in value)
    if len(set(normalized)) != len(normalized):
        raise ValueError("facets must be distinct questions.")
    return normalized


def _read_signal(row, sources, ambiguous_signals):
    """A native response belongs to the signal for the actual candidate line."""
    grasp = row.get("fate_grasp") or {}
    offsets = grasp.get("candidate_indices") or []
    scores = grasp.get("candidate_scores") or []
    minimum = grasp.get("alg_delta_rel")
    trace = {"decision": "abstain", "reason": "missing_line_signal_telemetry",
             "native_decision": (row.get("fog_decision") or {}).get("decision")}
    if len(offsets) != len(scores) or not finite(minimum) or minimum < 0:
        return trace, {}

    responses = {}
    for offset, score in zip(offsets, scores):
        if type(offset) is not int or offset not in sources or not finite(score) or score <= 0:
            continue
        identifier = sources[offset]
        responses[identifier] = max(responses.get(identifier, 0.0), score)
    if not responses:
        return trace, {}
    highest = max(responses.values())
    trace["native_required_margin"] = minimum
    normalized = {identifier: score / highest for identifier, score in responses.items()}
    if trace["native_decision"] != "emit":
        return {**trace, "reason": "native_withheld"}, normalized

    index = row.get("retrieval_corpus_idx")
    identifier = sources.get(index) if type(index) is int else None
    if identifier not in responses:
        return {**trace, "reason": "native_pick_has_no_signal"}, normalized
    if identifier in ambiguous_signals:
        return {**trace, "source_signal_id": identifier, "reason": "source_signal_collision"}, normalized
    selected = responses[identifier]
    competitor = max((score for key, score in responses.items() if key != identifier), default=0.0)
    margin = (selected - competitor) / selected
    trace.update(source_signal_id=identifier, relative_margin=margin, native_response=selected)
    if margin <= 0 or margin < minimum:
        return {**trace, "reason": "native_line_signals_not_separated"}, normalized
    return {**trace, "decision": "answer", "reason": "native_line_signal_separated", "source_index": index}, normalized


def resolve_bundle(rows, sources, *, ambiguous_signals=frozenset()):
    """Compose explicit, independently resolved facets, preserving source identity."""
    if not rows:
        return {"policy": POLICY, "decision": "abstain", "reason": "missing_facets",
                "facets": [], "distinct_source_signals": 0}
    results, responses = zip(*(_read_signal(row, sources, ambiguous_signals) for row in rows))
    signal_ids = {result["source_signal_id"] for result in results if result["decision"] == "answer"}
    facets = []
    for index, (result, response) in enumerate(zip(results, responses)):
        facets.append({"facet_index": index, **result,
                       "bundle_signal_responses": {key: response.get(key) for key in sorted(signal_ids)}})
    complete = all(facet["decision"] == "answer" for facet in facets)
    distinct = len(signal_ids) == len(facets)
    if not complete:
        reason = "one_or_more_facets_withheld"
    elif not distinct:
        reason = "facets_converged_on_same_source_signal"
    else:
        reason = "distinct_source_signals_ground_all_facets"
    return {"policy": POLICY, "decision": "answer" if complete and distinct else "abstain",
            "reason": reason, "facets": facets, "distinct_source_signals": len(signal_ids),
            "colliding_signal_count": len(ambiguous_signals)}
