import re

"""Each question follows one order: Valhalla corrects, the model thinks, Valhalla corrects.

The second correction removes words the evidence does not support.
It does not insert source words the model did not write.

By default, only facet-authorized sources are released. If any requested
facet is unverified, the release abstains instead of treating a full-document
fallback as fully authorized coverage, or emitting a partial joint answer.
The historical fallback can be reproduced with require_complete_verification=False
and legacy_full_fallback=True.
"""

from valhalla_server.fate_coverage import TOKEN, high_similarity_near_name

PROPOSAL_ERRORS = (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError)
KEEP = {"a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "is", "be", "not", "no", "yes"}


def _abstain(reason, steps):
    return {"decision": "abstain", "answer": "", "sources": [], "steps": steps, "reason": reason}


def authorized_source_indexes(trace, corpus):
    """Nominated sources the writer may read. Bidirectional support is not required."""
    chosen = []
    for facet in (trace or {}).get("facets") or []:
        if facet.get("decision") != "answer":
            continue
        indexes = list(facet.get("source_indexes") or [])
        if facet.get("source_index") is not None:
            indexes = [facet.get("source_index"), *indexes]
        for index in indexes:
            if isinstance(index, int) and 0 <= index < len(corpus) and index not in chosen:
                chosen.append(index)
    for index in (trace or {}).get("sources") or []:
        if isinstance(index, int) and 0 <= index < len(corpus) and index not in chosen:
            chosen.append(index)
    return chosen


def first_correction(trace, corpus, *, legacy_full_fallback=False, preserve_original_text=True):
    """Return authorized source indexes and the evidence records sent to the model.

    The default path never promotes unauthorized corpus lines. When
    *legacy_full_fallback* is true and no facet authorized a source, every
    nonempty line is used (historical bug / diagnostic reproduction).
    Evidence text keeps the original line when *preserve_original_text* is true
    so engine whitespace or false-positive token scrubs are not hidden.
    """
    chosen = authorized_source_indexes(trace, corpus)
    if not chosen and legacy_full_fallback:
        chosen = [index for index, line in enumerate(corpus) if isinstance(line, str) and line.strip()]
    if preserve_original_text:
        evidence = [{"id": index, "text": corpus[index]} for index in chosen]
    else:
        evidence = [{"id": index, "text": " ".join(corpus[index].split())} for index in chosen]
    return chosen, evidence


def second_correction(thought, corpus, sources):
    allowed = {token.casefold() for index in sources for token in TOKEN.findall(corpus[index])}
    allowed |= KEEP
    pieces, last = [], 0
    for match in TOKEN.finditer(thought):
        pieces.append(thought[last:match.start()])
        token = match.group()
        if token.casefold() in allowed or token.isdigit():
            pieces.append(token)
        last = match.end()
    pieces.append(thought[last:])
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", " ".join("".join(pieces).split()))
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", cleaned):
        content = [token for token in TOKEN.findall(sentence) if token.casefold() not in KEEP]
        if content:
            kept.append(sentence)
    return " ".join(kept)


def _before_step(sources, *, authorized, verification, legacy_full_fallback):
    return {
        "action": "valhalla_correct",
        "phase": "before",
        "sources": sources,
        "authorized_sources": list(authorized),
        "authorized_only": list(sources) == list(authorized) and not (
            legacy_full_fallback and not authorized
        ),
        "legacy_full_fallback": bool(legacy_full_fallback and sources and not authorized),
        "verification": verification,
    }


def _reading_evidence(organized, corpus):
    """Fate-organized candidate records the model may read. Not an emission grant."""
    if not organized or not corpus:
        return []
    seen = set()
    evidence = []
    for item in organized:
        if not isinstance(item, dict):
            continue
        index = item.get("id")
        if type(index) is not int or index in seen or not (0 <= index < len(corpus)):
            continue
        seen.add(index)
        evidence.append({"id": index, "text": corpus[index]})
    return evidence


def release_corrected(trace, corpus, proposal=None, *, require_complete_verification=True,
                      legacy_full_fallback=None, organized=None):
    """Front-stage check / correct / supplement — not the final emitter.

    Fate ``decide_official_output`` alone emits. When
    *require_complete_verification* is true, an unverified facet does not
    produce a joint answer here (thought is still recorded for Fate). 
    first_correction does not fall back to the full document. Set both flags
    to the historical values to reproduce the previous release path that could
    emit a partial joint answer from this stage alone.
    """
    if legacy_full_fallback is None:
        legacy_full_fallback = not require_complete_verification
    trace = trace or {}
    authorized = authorized_source_indexes(trace, corpus)
    verification = trace.get("reason")
    withheld = bool(require_complete_verification and trace.get("decision") != "answer")
    sources, evidence = first_correction(
        trace, corpus, legacy_full_fallback=legacy_full_fallback,
        preserve_original_text=True,
    )
    if not evidence:
        evidence = _reading_evidence(organized, corpus)
    before = _before_step(
        sources, authorized=authorized, verification=verification,
        legacy_full_fallback=legacy_full_fallback,
    )
    if proposal is None or not evidence:
        reason = (verification or "one_or_more_facets_unverified") if withheld else (
            "no_authorized_evidence" if not evidence else "no_joint_partner"
        )
        if not evidence and not withheld:
            reason = "no_authorized_evidence" if proposal is not None else "no_joint_partner"
        return _abstain(reason, [before])
    try:
        drafted = proposal(trace.get("question") or "", {}, evidence)
    except PROPOSAL_ERRORS:
        return _abstain(
            (verification or "one_or_more_facets_unverified") if withheld else "model_unavailable",
            [before],
        )
    if not isinstance(drafted, dict):
        return _abstain(
            (verification or "one_or_more_facets_unverified") if withheld else "model_abstained",
            [before],
        )
    raw_thought = drafted.get("answer")
    thought = " ".join(raw_thought.split()) if isinstance(raw_thought, str) else ""
    usage = drafted.get("usage") if isinstance(drafted.get("usage"), dict) else None
    thought_step = {
        "action": "model_thought",
        "answer": thought,
        "raw_answer": raw_thought if isinstance(raw_thought, str) else "",
        "decision": drafted.get("decision"),
        "sources": drafted.get("sources") if isinstance(drafted.get("sources"), list) else [],
        "usage": usage,
    }
    if withheld:
        # The bound model thought; Boost does not emit an unverified answer.
        return _abstain(verification or "one_or_more_facets_unverified", [before, thought_step])
    if not thought or drafted.get("decision") == "abstain":
        return _abstain("model_abstained", [before, thought_step])
    answer = second_correction(thought, corpus, sources)
    after = {"action": "valhalla_correct", "phase": "after", "answer": answer, "sources": sources}
    if not answer:
        return _abstain("model_abstained", [before, thought_step, after])
    question = trace.get("question") or ""
    similar = [index for index in sources
               if type(index) is int and 0 <= index < len(corpus)
               and high_similarity_near_name(question, corpus[index])]
    if similar:
        after["high_similarity_sources"] = similar
        return _abstain("high_similarity_near_name", [before, thought_step, after])
    payload = {
        "decision": "answer",
        "answer": answer,
        "sources": sources,
        "steps": [before, thought_step, after],
        "reason": "joint_answer",
        "model_thought": thought,
    }
    if usage:
        payload["usage"] = usage
    return payload
