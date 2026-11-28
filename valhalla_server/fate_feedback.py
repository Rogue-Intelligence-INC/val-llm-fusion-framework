"""Model replies stimulate a bounded Fate branch tied to one source revision."""

from hashlib import sha256
from http.client import HTTPException
import json
from uuid import uuid4

from valhalla_server.evidence_completion import native_responses
from valhalla_server.fate_combination import fragments
from valhalla_server.fate_coverage import CONFLICT
from valhalla_server.fate_field import finite, fragment_signal_id

MAX_EVENTS = 4
MAX_REPLY_CHARS = 500
PROBE_ERRORS = (HTTPException, OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError)


def _source_scores(row, corpus, approved):
    scores = native_responses(row, corpus)
    return {index: scores[index] for index in approved if index in scores}


def _leader(scores, corpus):
    return min(scores, key=lambda index: (-scores[index], corpus[index])) if scores else None


def _capture(row, state, index):
    grab = row.get("fate_grasp") or {}
    activity = dict(zip(grab.get("selected_fragments") or [], grab.get("fragment_scores") or []))
    candidates = [fragment for fragment in fragments(state)
                  if fragment.get("line_start") == fragment.get("line_end") == index]
    if len(candidates) != 1:
        return None
    fragment = candidates[0]
    patch = fragment.get("patch_vector")
    if not isinstance(patch, list) or not patch or not all(map(finite, patch)):
        return None
    strength = activity.get(fragment.get("id"))
    return {"signal_id": fragment_signal_id(fragment), "fragment_id": fragment["id"],
            "line_index": index, "activation": strength if finite(strength) else None,
            "selected_in_native_window": finite(strength) and strength > 0}


def _append(state, event, probe, original_size):
    lines = state["corpus"]
    value = event["text"]
    if value in lines:
        index = lines.index(value)
        if index < original_size:
            return state, {"status": "already_original", "line_index": index}
        row, repeated = probe(state, event["question"], [])
        signal = _capture(row, repeated, index) if repeated.get("corpus") == lines else None
        return state, {"status": "duplicate", "line_index": index, **(signal or {})}
    row, next_state = probe(state, event["question"], [value])
    if next_state.get("corpus") != [*lines, value]:
        raise RuntimeError("Feedback changed the source prefix")
    signal = _capture(row, next_state, len(lines))
    if signal is None:
        return state, {"status": "not_captured"}
    return next_state, {"status": "captured", **signal}


def run(verification, original, corpus, question, revision_id, feedback, enabled, probe, answer):
    """Return a diagnostic trace and optional next checkpoint. Originals authorize all output."""
    trace = {"enabled": enabled, "status": "not_called", "recovered_events": [], "context_sources": []}
    if verification["decision"] != "answer":
        return trace, None

    approved = verification["sources"]
    facets = verification["facets"]
    scope = sha256(json.dumps([question, [item["question"] for item in facets]], ensure_ascii=False)
                   .encode()).hexdigest()
    branch = original
    events = feedback.get("events", [])[-MAX_EVENTS:] if feedback.get("revision_id") == revision_id and enabled else []
    try:
        row, _ = probe(original, question, [])
        baseline = _source_scores(row, corpus, approved)
        primary = _leader(baseline, corpus)
        if primary is None:
            primary = approved[0]
    except PROBE_ERRORS:
        return {**trace, "status": "native_unavailable"}, None
    trace.update(original_leader=primary, original_scores=baseline)

    leader = primary
    try:
        for event in events:
            branch, reading = _append(branch, event, probe, len(corpus))
            trace["recovered_events"].append({"event_id": event["event_id"], **reading})
        if events:
            row, returned = probe(branch, question, [])
            if returned.get("corpus") != branch["corpus"]:
                raise RuntimeError("Feedback read changed the branch")
            if (row.get("fog_decision") or {}).get("reason") != CONFLICT:
                stimulated = _source_scores(row, corpus, approved)
                trace["feedback_scores"] = stimulated
                leader = _leader(stimulated, corpus)
    except PROBE_ERRORS:
        branch = original
        trace["recovery_status"] = "unavailable"
    trace["feedback_leader"] = leader

    prior = [index for event in events if event["scope"] == scope for index in event["context_sources"]]
    context = list(dict.fromkeys(index for index in [primary, *prior, leader] if index in approved))
    target = question
    if len(context) < len(approved):
        focus = [item["question"] for item in facets if item["source_index"] in context]
        target = "\n".join(focus) + " Answer in one complete sentence."
    trace["context_sources"] = context
    try:
        response = answer(target, {}, [{"id": index, "text": corpus[index]} for index in context])
    except PROBE_ERRORS:
        return {**trace, "status": "api_unavailable"}, None

    if not isinstance(response, dict) or type(response.get("answer")) is not str:
        return {**trace, "status": "invalid_api_response"}, None
    text = " ".join(response["answer"].split())
    trace["status"] = "completed"
    if not enabled or not text:
        return trace, None
    if len(text) > MAX_REPLY_CHARS:
        return {**trace, "capture": {"status": "reply_too_long"}}, None

    event = {"event_id": uuid4().hex, "question": question, "scope": scope, "text": text,
             "context_sources": context}
    try:
        _, reading = _append(branch, event, probe, len(corpus))
    except PROBE_ERRORS:
        return {**trace, "capture": {"status": "native_unavailable"}}, None
    trace["capture"] = {"event_id": event["event_id"], **reading}
    if reading["status"] not in {"captured", "duplicate"}:
        return trace, None
    return trace, {"revision_id": revision_id, "events": [*events, event][-MAX_EVENTS:]}
