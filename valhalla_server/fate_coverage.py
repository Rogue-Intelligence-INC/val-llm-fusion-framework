"""Fate-owned release gate for an explicit set of requested facts."""

from collections import Counter
from difflib import SequenceMatcher
from http.client import HTTPException
import re

from valhalla_server.choice_signals import (
    collect_official_signals,
    infer_choice_options,
    joint_signal_strengthen_enabled,
    run_choice_probe,
)
from valhalla_server.fuzzy_signals import analyze_fuzzy_signals, fuzzy_emit_reason
from valhalla_server.evidence_completion import candidate_pool, native_responses
from valhalla_server.fate_field import finite

POLICY = "fate_verified"
CONFLICT = "fate_native_conflict"
TOKEN = re.compile(r"\w+(?:[.'’\-]\w+)*")
REFERENCE_WINDOW = 4
# Function words are not distinctive contrast. Shared-preamble / field-context
# stimuli that are mostly these tokens are poor reverse competitors and can
# also produce unreadable controls such as "the to the".
_CONTEXT_STOP = {
    "a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "is", "be", "not",
    "no", "yes", "do", "did", "does", "i", "me", "my", "you", "your", "we", "our",
    "it", "its", "at", "by", "with", "from", "as", "that", "this", "these", "those",
    "what", "which", "who", "whom", "how", "when", "where", "why", "tell", "list",
    "give", "report", "provide", "please",
}
# Historical nearby matching used SequenceMatcher ratio >= 2/3, which treats
# "22" and "2023" as interchangeable. Require a tighter, same-kind match.
_NEARBY_RATIO = 0.8


def _content_tokens(tokens):
    return [token for token in tokens if token.casefold() not in _CONTEXT_STOP]


def _reference_context(facets):
    # Shared question text is a reference stimulus, never a match against evidence.
    # Keep content words only so preambles are not "For a wall ... do I".
    tokens = [TOKEN.findall(facet) for facet in facets]
    shared = set.intersection(*({token.casefold() for token in _content_tokens(row)} for row in tokens))
    if not shared:
        return ""
    context = " ".join(dict.fromkeys(token for token in tokens[0] if token.casefold() in shared))
    if context and all(context.casefold() != " ".join(row).casefold() for row in tokens):
        return context
    return ""


def _field_context(question, candidates):
    window = sorted(candidates, key=lambda line: -line["score"])[:REFERENCE_WINDOW]
    if len(window) < 3:
        # A tiny corpus has no meaningful candidate consensus. Use a shortened
        # query as the control stimulus and keep the same reverse signal gate.
        tokens = list(TOKEN.finditer(question))
        if len(tokens) > 1:
            return question[:tokens[max(0, len(tokens) - 4)].end()]
        return ""
    counts = Counter(token for line in window for token in set(TOKEN.findall(line["text"].casefold())))
    majority = len(window) // 2 + 1
    focus = TOKEN.findall(question)
    broad = [token for token in _content_tokens(focus) if counts[token.casefold()] >= majority]
    content_focus = _content_tokens(focus)
    if broad and len(broad) < len(content_focus):
        return " ".join(broad)
    return ""


def numeric_terms_compatible(question_term, source_term) -> bool:
    """Whether a source numeric token is a legitimate nearby swap for one in the question.

    The historical threshold (ratio >= 2/3) treats "22" and "2023" as a match.
    That builds a near-duplicate contrast question and can reject a correctly
    forwarded line. Years and short numbers are different kinds of identifiers.
    """
    left, right = question_term.casefold(), source_term.casefold()
    if left == right or not left or not right:
        return False
    if not any(map(str.isdigit, left)) or not any(map(str.isdigit, right)):
        return False
    if abs(len(left) - len(right)) >= 2:
        return False
    if (len(left) == 4 and left.isdigit()) != (len(right) == 4 and right.isdigit()):
        return False
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= _NEARBY_RATIO


def historical_nearby_ratio(question_term, source_term) -> float:
    """Diagnostic: the engine-adjacent historical similarity score."""
    return SequenceMatcher(None, question_term.casefold(), source_term.casefold(), autojunk=False).ratio()


def high_similarity_near_name(question, text) -> bool:
    """Whether a passage uses a high-similarity identifier of a requested one.

    Official Fate Boost high-similarity judgment: nearby numeric or coded
    identifiers (tightened from the historical SequenceMatcher 2/3 threshold
    to same-kind matches at ratio >= 0.8). An exact identifier in the
    passage is not a near-name. Used so an over-similar entity's value is
    not emitted as the answer for the requested entity.
    """
    return bool(_nearby_references(question or "", text or ""))


def _nearby_references(question, text):
    # Generate counterfactual stimuli from the evidence spelling. Only Fate's
    # responses to the resulting stimuli can admit or reject a source.
    source_terms = sorted({term for term in TOKEN.findall(text.casefold()) if any(map(str.isdigit, term))})
    swaps = []
    for match in TOKEN.finditer(question):
        word = match.group().casefold()
        if not any(map(str.isdigit, word)) or word in source_terms:
            continue
        ranked = ((SequenceMatcher(None, word, term, autojunk=False).ratio(), term)
                  for term in source_terms)
        best = max((item for item in ranked if numeric_terms_compatible(word, item[1])),
                   default=(0.0, ""))
        if best[1]:
            swaps.append((best[0], question[:match.start()] + best[1] + question[match.end():]))
    return [text for _, text in sorted(swaps, reverse=True)[:REFERENCE_WINDOW]]


def _binding(index, question, candidate, candidates, facets, context, prepare_reverse):
    references = list(facets)
    background = context or _field_context(question, candidates)
    nearby = _nearby_references(question, candidate["text"])
    # Always keep a control stimulus in the reverse corpus so Fate has contrast.
    # The margin test below ignores this control when sibling facets or
    # legitimate nearby swaps exist (see competitor_kind). Removing the
    # preamble from the corpus itself changed scores and caused c02 to bind
    # the lab modem profile LINK-27 instead of on-site LINK-29.
    if background:
        references.append(background)
    references.extend(nearby)
    references = list(dict.fromkeys(references))
    if len(references) < 2:
        return {"reason": "missing_contrast_reference"}
    reverse_row = prepare_reverse(references)(candidate["text"])
    if (reverse_row.get("fog_decision") or {}).get("reason") == CONFLICT:
        return {"reason": CONFLICT}
    back = native_responses(reverse_row, references)
    strength = back.get(index, 0.0)
    current = references[index] if 0 <= index < len(references) else None
    facet_keys = {item.casefold() for item in facets}
    nearby_keys = {item.casefold() for item in nearby}
    control_keys = {background.casefold()} if background else set()
    true_others = []
    control_others = []
    per_ref = []
    for target, value in back.items():
        if target == index:
            per_ref.append({"index": target, "text": references[target] if 0 <= target < len(references) else None,
                            "score": value, "role": "current_facet"})
            continue
        text = references[target] if 0 <= target < len(references) else ""
        key = text.casefold()
        if key in facet_keys or key in nearby_keys:
            true_others.append(value)
            role = "sibling_facet" if key in facet_keys else "nearby_swap"
        else:
            control_others.append(value)
            role = "control_stimulus"
        per_ref.append({"index": target, "text": text, "score": value, "role": role})
    # Competitors used for the margin test are other requested facts and
    # legitimate nearby identifier swaps, not the control preamble.
    if true_others:
        other = max(true_others)
        other_kind = "true_contrast"
    else:
        other = max(control_others, default=0.0)
        other_kind = "control_stimulus"
    floor = (reverse_row.get("fate_grasp") or {}).get("alg_delta_rel")
    margin = (strength - other) / strength if strength else None
    accepted = (finite(margin) and other > 0 and finite(floor) and floor >= 0 and margin > 0 and margin >= floor)
    return {"reason": "bidirectional_fate_support" if accepted else "facet_signal_not_distinct",
            "reverse_strength": strength, "reverse_competitor": other, "reverse_margin": margin,
            "native_required_margin": floor, "references": references,
            "competitor_kind": other_kind, "reverse_reference_scores": per_ref}


def _check_facet(index, question, row, session, corpus, facets, context, prepare_reverse, include_indexes=None):
    native = row.get("fog_decision") or {}
    trace = {"question": question, "decision": "abstain", "native_reason": native.get("reason")}
    if native.get("reason") == CONFLICT:
        return {**trace, "reason": CONFLICT}
    scores = native_responses(row, corpus)
    if not scores:
        return {**trace, "reason": "no_fate_response"}
    leader = max(scores, key=scores.get)
    if any(index != leader and score == scores[leader] and corpus[index] != corpus[leader]
           for index, score in scores.items()):
        return {**trace, "reason": "forward_signal_tie"}
    candidates = candidate_pool(row, session, corpus, scores, {"sources": [leader]}, field_first=True,
                                 include_indexes=include_indexes)
    top = candidates[0]
    floor = (row.get("fate_grasp") or {}).get("alg_delta_rel")
    field = [candidate for candidate in candidates[1:]
             if candidate["method"] == "coupled_container_cross_check" and finite(floor) and 0 <= floor < 1
             and candidate["score"] >= top["score"] * (1. - floor)]
    # Bind the forward leader, then coupled field supplements, then other
    # direct Fate-ranked lines already in the pool. Previously only the leader
    # and coupled supplements were reverse-checked, so a correctly ranked
    # second source was never considered after the leader failed reverse.
    queued_methods = {"direct_fate_response", "primary"}
    if include_indexes:
        queued_methods.update({"joint_signal_strengthen", "dual_strength_signal", "fuzzy_complement_signal"})
    direct = [item for item in candidates[1:]
              if item["method"] in queued_methods
              and item["id"] not in {top["id"], *(entry["id"] for entry in field)}]
    queued, seen = [], set()
    for item in [top, *field, *direct]:
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        queued.append(item)
    trace.update(highest_source=top["id"], field_supplements=[item["id"] for item in field],
                 also_checked_direct=[item["id"] for item in direct], checks=[])
    for candidate in queued:
        checked = _binding(index, question, candidate, candidates, facets, context, prepare_reverse)
        trace["checks"].append({"candidate_source_index": candidate["id"], "forward_score": candidate["score"],
                                "method": candidate["method"], **checked})
        if checked["reason"] == "bidirectional_fate_support":
            return {**trace, "decision": "answer", "reason": checked["reason"], "source_index": candidate["id"]}
        if checked["reason"] == CONFLICT:
            break
    return {**trace, "reason": (trace["checks"][-1]["reason"] if trace["checks"] else "no_fate_response")}


def _joint_includes_for_verify(question, corpus, row):
    """Nominate verify-pool lines: test-flag strengthen, plus fuzzy complements.

    Fuzzy complements are a product-path mechanism. They only enter the pool
    for checking; they do not loosen require_complete_verification.
    The test-time LLM probe still runs only when the named flag is on.
    """
    scores = native_responses(row or {}, corpus)
    options = infer_choice_options(question, corpus)
    probe = None
    strengthen = joint_signal_strengthen_enabled()
    if strengthen:
        try:
            from valhalla_server.model_binding import complete as bound_complete
            probe = run_choice_probe(question, options, corpus, scores, complete=bound_complete)
        except (HTTPException, OSError, RuntimeError, ValueError, KeyError, TypeError):
            probe = {"ok": False, "error": "choice_probe_unavailable"}
    signals = collect_official_signals(
        question=question, corpus=corpus, responses=scores, llm_probe=probe,
    )
    fuzzy = analyze_fuzzy_signals(question=question, choice_signals=signals, line_signals=signals.get("line_signals"))
    includes = []
    seen = set()
    if strengthen:
        for index in signals.get("strengthen_indexes") or []:
            if type(index) is int and index not in seen:
                includes.append((index, "joint_signal_strengthen"))
                seen.add(index)
    if fuzzy.get("is_fuzzy"):
        for index in fuzzy.get("complement_indexes") or []:
            if type(index) is int and index not in seen:
                includes.append((index, "fuzzy_complement_signal"))
                seen.add(index)
    compact = {
        "joint_signal_strengthen": bool(strengthen),
        "strengthen_indexes": list(signals.get("strengthen_indexes") or []),
        "is_choice": bool(signals.get("is_choice")),
        "options": list((signals.get("options") or {}).get("options") or []),
        "scheme": (signals.get("options") or {}).get("scheme"),
        "llm_probe": signals.get("llm_probe"),
        "line_signals": list(signals.get("line_signals") or [])[:16],
        "fuzzy": {
            "is_fuzzy": bool(fuzzy.get("is_fuzzy")),
            "reasons": list((fuzzy.get("field") or {}).get("reasons") or []),
            "joint_candidate": fuzzy.get("joint_candidate"),
            "complement_indexes": list(fuzzy.get("complement_indexes") or []),
        },
    }
    return includes or None, compact, probe


def verify(question, facets, corpus, probe, prepare_reverse, include_indexes=None):
    trace = {"policy": POLICY, "decision": "abstain", "sources": [], "facets": []}
    if not facets:
        return {**trace, "reason": "explicit_facets_required"}
    try:
        whole, session = probe(question)
        context = _reference_context(facets) if len(facets) > 1 else ""
        trace["engine_decision"] = (whole.get("fog_decision") or {}).get("decision")
        trace["engine_reason"] = (whole.get("fog_decision") or {}).get("reason")
        if trace["engine_reason"] == CONFLICT:
            trace["native_conflict"] = (whole.get("fate_grasp") or {}).get("conflict")
            return {**trace, "reason": CONFLICT}
        if include_indexes is None:
            include_indexes, pre_signals, pre_probe = _joint_includes_for_verify(question, corpus, whole)
            if pre_signals:
                trace["pre_verify_joint_signals"] = pre_signals
                if pre_probe is not None:
                    trace["pre_verify_llm_probe"] = pre_probe
                trace["joint_signal_strengthen"] = bool(pre_signals.get("joint_signal_strengthen"))
                if (pre_signals.get("fuzzy") or {}).get("is_fuzzy"):
                    trace["pre_verify_fuzzy"] = pre_signals.get("fuzzy")
        trace["reference_context"] = context
        for index, facet in enumerate(facets):
            try:
                row, state = (whole, session) if facet == question else probe(facet)
                trace["facets"].append(_check_facet(index, facet, row, state, corpus, facets, context, prepare_reverse, include_indexes=include_indexes))
            except (HTTPException, OSError) as exc:
                # Record the failing facet and keep going so later facets are
                # not dropped from the diagnostic trace (m02 lost facet 2).
                trace["facets"].append({
                    "question": facet,
                    "decision": "abstain",
                    "reason": "native_probe_unavailable",
                    "error_type": type(exc).__name__,
                })
    except (HTTPException, OSError):
        if not trace["facets"]:
            return {**trace, "reason": "native_probe_unavailable"}
    if not trace["facets"]:
        return {**trace, "reason": "native_probe_unavailable"}
    if any(part["decision"] != "answer" for part in trace["facets"]):
        return {**trace, "reason": "one_or_more_facets_unverified"}
    sources = list(dict.fromkeys(part["source_index"] for part in trace["facets"]))
    return {**trace, "decision": "answer", "reason": "all_facets_fate_verified", "sources": sources}



def exact_identifier_source_indexes(question, corpus):
    """Corpus lines that carry the question's exact coded identifiers.

    Official dual-strength judgment uses this so two exact-entity records
    are judged together even when first-pass Fate scores were unequal.
    A high-similarity near-name (Unit-34 vs Unit-34X) is not an exact match.
    """
    terms = [token.casefold() for token in TOKEN.findall(question or "") if any(map(str.isdigit, token))]
    if not terms:
        return []
    found = []
    for index, line in enumerate(corpus or []):
        have = {token.casefold() for token in TOKEN.findall(line or "")}
        if all(term in have for term in terms):
            found.append(index)
    return found


def exact_identifier_distinct_indexes(question, corpus):
    """Exact-identifier lines, first occurrence of each distinct text."""
    distinct = []
    seen = set()
    corpus = list(corpus or [])
    for index in exact_identifier_source_indexes(question, corpus):
        key = (corpus[index] or "").strip().casefold()
        if key not in seen:
            seen.add(key)
            distinct.append(index)
    return distinct


def divergent_dual_strength_indexes(question, corpus):
    """Two or more exact-entity records that point to different answers.

    Official dual-strength judgment treats these as still tied when there is
    no explicit supersession, even if first-pass Fate scores were unequal.
    An empty list means there is no divergent dual-strength conflict.
    """
    from valhalla_server.bound_fate import explicit_supersession_among

    distinct = exact_identifier_distinct_indexes(question, corpus)
    if len(distinct) >= 2 and not explicit_supersession_among(list(corpus or []), distinct):
        return distinct
    return []


def _thought_recorded(release):
    if not isinstance(release, dict):
        return False
    if release.get("model_thought"):
        return True
    for step in release.get("steps") or []:
        if isinstance(step, dict) and step.get("action") == "model_thought":
            return True
    return False


def _high_similarity_sources(question, corpus, indexes):
    similar = []
    for index in indexes:
        if type(index) is int and 0 <= index < len(corpus) and high_similarity_near_name(question, corpus[index]):
            if index not in similar:
                similar.append(index)
    return similar


def _authorized_source_indexes(verification, corpus):
    chosen = []
    for facet in (verification or {}).get("facets") or []:
        index = facet.get("source_index")
        if facet.get("decision") == "answer" and type(index) is int and 0 <= index < len(corpus):
            if index not in chosen:
                chosen.append(index)
    for index in (verification or {}).get("sources") or []:
        if type(index) is int and 0 <= index < len(corpus) and index not in chosen:
            chosen.append(index)
    return chosen


def _choice_channel(choice_signals):
    if not choice_signals:
        return None
    options = choice_signals.get("options") or {}
    return {
        "is_choice": bool(choice_signals.get("is_choice")),
        "scheme": options.get("scheme"),
        "options": list(options.get("options") or []),
        "option_texts": dict(options.get("option_texts") or {}),
        "option_signals": choice_signals.get("option_signals") or {},
        "conflict_reason": choice_signals.get("conflict_reason"),
        "source": options.get("source"),
    }


def _joint_strength_channel(choice_signals):
    if not choice_signals:
        return None
    return {
        "flag": "VALHALLA_TEST_JOINT_SIGNAL_STRENGTHEN",
        "joint_signal_strengthen": bool(choice_signals.get("joint_signal_strengthen")),
        "line_signals": list(choice_signals.get("line_signals") or [])[:16],
        "strengthen_indexes": list(choice_signals.get("strengthen_indexes") or []),
        "llm_probe": choice_signals.get("llm_probe"),
    }


def _fuzzy_channel(fuzzy_analysis):
    if not fuzzy_analysis:
        return None
    gravity = fuzzy_analysis.get("gravity") or {}
    return {
        "is_fuzzy": bool(fuzzy_analysis.get("is_fuzzy")),
        "reasons": list((fuzzy_analysis.get("field") or {}).get("reasons") or []),
        "field": fuzzy_analysis.get("field") or {},
        "signals": list(fuzzy_analysis.get("signals") or []),
        "complementarity": list(fuzzy_analysis.get("complementarity") or []),
        "gravity": {
            "raw_peak_id": gravity.get("raw_peak_id"),
            "raw_peak_option": gravity.get("raw_peak_option"),
            "joint_option": gravity.get("joint_option"),
            "domination_averted": bool(gravity.get("domination_averted")),
            "basins": list(gravity.get("basins") or []),
            "pairs": list(gravity.get("pairs") or []),
            "attraction": gravity.get("attraction") or {},
        },
        "joint_candidate": fuzzy_analysis.get("joint_candidate") or {},
        "complement_indexes": list(fuzzy_analysis.get("complement_indexes") or []),
    }


def decide_official_output(question, corpus, verification, completion, release, *,
                           require_complete_verification=True, organized=None, choice_signals=None,
                           fuzzy_analysis=None):
    """Fate makes the official emission decision after all channels are unified.

    Official Fate Boost dual-strength judgment (双向/双强): forward two-record
    contrast (``forward_signal_tie`` plus ``explicit_supersession_among``) and
    bidirectional support (``reverse_strength`` vs ``reverse_competitor``).
    After verify, joint supplement (``complete`` / local_judge), the bound
    model's thought, high-similarity near-name signals, and — when two
    strong signals point to different answers — dual-strength 补强
    (``complete`` with both exact records in the pool) are collected,
    this layer is the last authority on what is emitted. It decides on the
    post-补强 picture. It does not skip the model thought and does not
    loosen ``require_complete_verification``.
    """
    verification = verification or {}
    completion = completion if isinstance(completion, dict) else {}
    release = dict(release or {})
    corpus = list(corpus or [])
    authorized = _authorized_source_indexes(verification, corpus)
    emit_sources = [index for index in (release.get("sources") or []) if type(index) is int]
    similar = _high_similarity_sources(question, corpus, list(dict.fromkeys([*emit_sources, *authorized])))
    distinct = exact_identifier_distinct_indexes(question, corpus)
    unresolved = bool(divergent_dual_strength_indexes(question, corpus))
    reinforced = bool(completion.get("dual_strength_reinforcement"))
    reinforcement_indexes = completion.get("dual_strength_indexes") if isinstance(completion.get("dual_strength_indexes"), list) else []
    final = {
        "authority": "fate",
        "policy": POLICY,
        "channels": {
            "verify_decision": verification.get("decision"),
            "verify_reason": verification.get("reason"),
            "evidence_completion": {
                "status": completion.get("status"),
                "decision": completion.get("decision"),
                "reason": completion.get("reason"),
                "sources": completion.get("sources") if isinstance(completion.get("sources"), list) else [],
                "dual_strength_reinforcement": reinforced,
            },
            "model_thought": _thought_recorded(release),
            "high_similarity_sources": similar,
            "dual_strength_indexes": distinct,
            "dual_strength_unresolved": unresolved,
            "dual_strength_reinforcement": reinforced,
            "dual_strength_reinforcement_indexes": reinforcement_indexes,
            "organized_ids": [item.get("id") for item in (organized or []) if isinstance(item, dict)],
        },
    }

    def finish(decision, reason):
        # Choice/joint signals never upgrade an abstain to an answer, and never
        # loosen require_complete_verification. A verified emit may still be
        # withheld when the bound LLM thought and the joint option leader conflict.
        emitted_answer = None
        if decision == "answer" and (choice_signals or {}).get("conflict_reason"):
            decision = "abstain"
            reason = choice_signals["conflict_reason"]
        if decision == "answer" or (require_complete_verification and verification.get("decision") != "answer"):
            # Fuzzy joint may rewrite a verified emit, or confirm an abstain; it
            # never promotes an unverified item to an answer.
            gate, gate_reason, gate_answer = fuzzy_emit_reason(fuzzy_analysis, verification, {**release, "decision": decision, "answer": release.get("answer")})
            if gate == "abstain":
                decision = "abstain"
                reason = gate_reason or reason
            elif gate == "answer" and decision == "answer" and gate_answer:
                reason = gate_reason or reason
                emitted_answer = gate_answer
        final["decision"] = decision
        final["reason"] = reason
        choice_channel = _choice_channel(choice_signals)
        strength_channel = _joint_strength_channel(choice_signals)
        fuzzy_channel = _fuzzy_channel(fuzzy_analysis)
        if choice_channel:
            final["channels"]["choice_signals"] = choice_channel
        if strength_channel:
            final["channels"]["joint_signal_strength"] = strength_channel
        if fuzzy_channel:
            final["channels"]["fuzzy_signals"] = fuzzy_channel
        payload = {**release, "decision": decision, "reason": reason, "fate_final": final}
        if emitted_answer is not None and decision == "answer":
            payload["answer"] = emitted_answer
        if decision != "answer":
            payload["answer"] = ""
            payload["sources"] = []
        if similar:
            payload["high_similarity_sources"] = similar
        if choice_channel:
            payload["choice_signals"] = choice_channel
        if strength_channel:
            payload["joint_signal_strength"] = strength_channel
        if fuzzy_channel:
            payload["fuzzy_signals"] = fuzzy_channel
        return payload

    if require_complete_verification and verification.get("decision") != "answer":
        return finish("abstain", verification.get("reason") or "one_or_more_facets_unverified")
    if similar and release.get("decision") == "answer":
        return finish("abstain", "high_similarity_near_name")
    if unresolved and release.get("decision") == "answer":
        # Two exact-entity records with no explicit supersession: Fate withholds
        # a previously authorized singleton (or any emit) at the final layer.
        return finish("abstain", "forward_signal_tie")
    return finish(release.get("decision") or "abstain", release.get("reason") or "model_abstained")


def review(verification, question, corpus, judge):
    """The optional model can audit the exact sources Fate already authorized."""
    if verification["decision"] != "answer" or judge is None:
        return {"status": "not_called"}
    sources = verification["sources"]
    candidates = [{"id": index, "text": corpus[index]} for index in sources]
    try:
        proposal = judge(question, {}, candidates)
    except (HTTPException, OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError):
        return {"status": "unavailable"}
    if isinstance(proposal, dict) and set(proposal) == {"decision", "sources"}:
        ids = proposal["sources"]
        if (proposal["decision"] == "complete" and isinstance(ids, list) and len(ids) == len(sources)
                and all(type(index) is int for index in ids) and set(ids) == set(sources)):
            return {"status": "agreed"}
    return {"status": "disagreed"}
