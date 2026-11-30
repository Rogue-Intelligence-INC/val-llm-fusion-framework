"""Fate-owned release gate for an explicit set of requested facts."""

from collections import Counter
from difflib import SequenceMatcher
from http.client import HTTPException
import re

from valhalla_server.choice_signals import (
    collect_official_signals,
    joint_signal_strengthen_enabled,
)
from valhalla_server.fuzzy_signals import analyze_fuzzy_signals
from valhalla_server.evidence_completion import candidate_pool, native_responses
from valhalla_server.fate_field import finite
from valhalla_server.sequence_signals import (
    detect_sequence_structure,
    integrated_energy_field,
    line_signal_id,
    sequence_include_indexes,
)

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


def _identifier_terms(text) -> list[str]:
    return [token for token in TOKEN.findall(text or "") if any(map(str.isdigit, token))]


def identifier_signal_id(term: str) -> str:
    """Exact Fate signal id for one coded identifier token."""
    return line_signal_id((term or "").casefold())


def numeric_terms_compatible(question_term, source_term) -> bool:
    """Fuzzy nearby swaps are retired. Exact signal ids only — never a near-match."""
    del question_term, source_term
    return False


def historical_nearby_ratio(question_term, source_term) -> float:
    """Diagnostic only: legacy fuzzy ratio (not used for official gates)."""
    return SequenceMatcher(None, question_term.casefold(), source_term.casefold(), autojunk=False).ratio()


def high_similarity_near_name(question, text) -> bool:
    """Foreign exact identifier signals without the requested exact signal set.

    Uses precise ``sig_`` ids of coded tokens — not fuzzy text ratios.
    An exact carrier of every question identifier signal is not a near-name.
    """
    q_terms = _identifier_terms(question or "")
    line_terms = _identifier_terms(text or "")
    if not q_terms or not line_terms:
        return False
    q_sigs = {identifier_signal_id(term) for term in q_terms}
    line_sigs = {identifier_signal_id(term) for term in line_terms}
    foreign = line_sigs - q_sigs
    return bool(foreign) and not q_sigs.issubset(line_sigs)


def _nearby_references(question, text):
    """No fuzzy near-name counterfactuals — exact signal ids only.

    Kept as an empty list so reverse binding never invents SequenceMatcher swaps.
    """
    del question, text
    return []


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


# Reverse / judge prompts cannot ingest a whole longbench/RULER haystack line.
_BIND_TEXT_CHARS = 4000


def _group_signal_candidates(structure, corpus, scores):
    """Sequence corpora: each signal group is one forward candidate (same channel).

    Binding sees a truncated representative leader line (not full-group concat,
    not a megabyte haystack line). ``member_indexes`` still carry the whole
    signal for later write-pool selection.
    """
    energy = integrated_energy_field(structure, corpus, scores)
    out = []
    for group in energy.get("groups") or []:
        members = [i for i in (group.get("member_indexes") or []) if type(i) is int and 0 <= i < len(corpus)]
        if not members:
            continue
        leader = members[0]
        layers = group.get("layers") or []
        if layers:
            leader = max(layers, key=lambda row: (row.get("layer_strength") or 0.0, row.get("depth") or 0))["index"]
        raw = corpus[leader] or ""
        text = raw if len(raw) <= _BIND_TEXT_CHARS else raw[:_BIND_TEXT_CHARS]
        out.append({
            "id": leader,
            "text": text,
            "score": float(group.get("strength") or 0.0),
            "method": "sequence_id_signal",
            "signal_id": group.get("signal_id") or group.get("group_id"),
            "member_indexes": members,
            "group_as_signal": True,
        })
    out.sort(key=lambda row: (-row["score"], row["id"]))
    return out, energy


def _check_facet(index, question, row, session, corpus, facets, context, prepare_reverse, include_indexes=None):
    """One verify channel for ordinary and sequence facets: forward pool + reverse binding.

    Sequence corpora treat each signal group as one signal for ranking; reverse
    binding uses the leader line text only.
    """
    native = row.get("fog_decision") or {}
    trace = {"question": question, "decision": "abstain", "native_reason": native.get("reason")}
    if native.get("reason") == CONFLICT:
        return {**trace, "reason": CONFLICT}
    scores = native_responses(row, corpus)
    if not scores:
        return {**trace, "reason": "no_fate_response"}
    structure = detect_sequence_structure(question, corpus)
    trace["sequence"] = {
        "kind": structure.get("kind"),
        "is_sequence": structure.get("is_sequence"),
        "member_indexes": list(structure.get("member_indexes") or [])[:32],
    }
    seq_includes = sequence_include_indexes(structure, scores, corpus=corpus)
    merged_includes = list(include_indexes or []) + seq_includes
    leader = max(scores, key=scores.get)
    if any(index != leader and score == scores[leader] and corpus[index] != corpus[leader]
           for index, score in scores.items()):
        # Sequence documents often have many equal distractors; prefer sequence energy.
        if not structure.get("is_sequence"):
            return {**trace, "reason": "forward_signal_tie"}
    # Prefer integrated-field leader as primary when the corpus is a sequence.
    field_leader = None
    energy = None
    group_candidates = []
    if structure.get("is_sequence"):
        group_candidates, energy = _group_signal_candidates(structure, corpus, scores)
        field_leader = energy.get("leader_index")
        trace["sequence_energy"] = energy
        trace["energy_field"] = energy
    primary_source = field_leader if type(field_leader) is int else leader
    line_candidates = candidate_pool(
        row, session, corpus, scores, {"sources": [primary_source]}, field_first=True,
        include_indexes=merged_includes or None,
    )
    # Same channel: sequence uses group-as-signal candidates first; else line pool.
    candidates = group_candidates or line_candidates
    if not candidates:
        return {**trace, "reason": "no_fate_response"}
    top = candidates[0]
    floor = (row.get("fate_grasp") or {}).get("alg_delta_rel")
    field = []
    direct = []
    if not group_candidates:
        field = [candidate for candidate in candidates[1:]
                 if candidate["method"] == "coupled_container_cross_check" and finite(floor) and 0 <= floor < 1
                 and candidate["score"] >= top["score"] * (1. - floor)]
        queued_methods = {"direct_fate_response", "primary", "sequence_id_signal"}
        if merged_includes:
            queued_methods.update({
                "joint_signal_strengthen", "dual_strength_signal", "multi_strength_signal",
                "fuzzy_complement_signal",
            })
        direct = [item for item in candidates[1:]
                  if item["method"] in queued_methods
                  and item["id"] not in {top["id"], *(entry["id"] for entry in field)}]
        queued, seen = [], set()
        for item in [top, *field, *direct]:
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            queued.append(item)
    else:
        queued, seen = [], set()
        for item in candidates:
            key = item.get("signal_id") or item["id"]
            if key in seen:
                continue
            seen.add(key)
            queued.append(item)
    trace.update(highest_source=top["id"], field_supplements=[item["id"] for item in field],
                 also_checked_direct=[item["id"] for item in direct], checks=[])
    binding_pool = line_candidates or candidates
    for candidate in queued:
        checked = _binding(index, question, candidate, binding_pool, facets, context, prepare_reverse)
        trace["checks"].append({"candidate_source_index": candidate["id"], "forward_score": candidate["score"],
                                "method": candidate["method"], **checked})
        if checked["reason"] == "bidirectional_fate_support":
            payload = {
                **trace,
                "decision": "answer",
                "reason": checked["reason"],
                "source_index": candidate["id"],
            }
            members = [i for i in (candidate.get("member_indexes") or []) if type(i) is int]
            if candidate.get("group_as_signal") and members:
                payload["winner_indexes"] = members
                payload["sequence_sources"] = list(
                    (energy or {}).get("ranked_indexes") or structure.get("member_indexes") or members
                )
                if candidate.get("signal_id"):
                    payload["winner_signal_id"] = candidate["signal_id"]
            return payload
        if checked["reason"] == CONFLICT:
            break
    return {**trace, "reason": (trace["checks"][-1]["reason"] if trace["checks"] else "no_fate_response")}


def _joint_includes_for_verify(question, corpus, row):
    """Nominate verify-pool lines from Fate/boost signals (no LLM process here).

    LLM selection process runs once later on the ask path (sequential). Verify
    only signalizes Fate boost / line / selection field so pool nomination and
    facet check share one system without a second probe entry.
    """
    from valhalla_server.pool_nomination import nominate_write_pool_indexes

    scores = native_responses(row or {}, corpus)
    strengthen = joint_signal_strengthen_enabled()
    # Sequential: no run_choice_probe here — ask owns the single LLM process.
    signals = collect_official_signals(
        question=question, corpus=corpus, responses=scores, thought=None, llm_probe=None,
    )
    fuzzy = analyze_fuzzy_signals(question=question, choice_signals=signals, line_signals=signals.get("line_signals"))
    extra = []
    seen = set()
    if strengthen:
        for index in signals.get("strengthen_indexes") or []:
            if type(index) is int and index not in seen:
                extra.append((index, "joint_signal_strengthen"))
                seen.add(index)
    if fuzzy.get("is_fuzzy"):
        for index in fuzzy.get("complement_indexes") or []:
            if type(index) is int and index not in seen:
                extra.append((index, "fuzzy_complement_signal"))
                seen.add(index)
    includes = nominate_write_pool_indexes(
        question, corpus, scores, choice_signals=signals, extra_includes=extra,
    )
    compact = {
        "joint_signal_strengthen": bool(strengthen),
        "strengthen_indexes": list(signals.get("strengthen_indexes") or []),
        "is_choice": bool(signals.get("is_choice")),
        "options": list((signals.get("options") or {}).get("options") or []),
        "scheme": (signals.get("options") or {}).get("scheme"),
        "llm_probe": None,
        "line_signals": list(signals.get("line_signals") or [])[:16],
        "pool_nomination": [
            {"index": item[0], "method": item[1]}
            for item in includes
            if isinstance(item, (tuple, list)) and len(item) == 2
        ],
        "fuzzy": {
            "is_fuzzy": bool(fuzzy.get("is_fuzzy")),
            "reasons": list((fuzzy.get("field") or {}).get("reasons") or []),
            "joint_candidate": fuzzy.get("joint_candidate"),
            "complement_indexes": list(fuzzy.get("complement_indexes") or []),
        },
        "signal_pipeline": "verify_boost_then_ask_llm",
    }
    return includes or None, compact, None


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
    sources = []
    for part in trace["facets"]:
        for index in part.get("sequence_sources") or []:
            if type(index) is int and index not in sources:
                sources.append(index)
        index = part.get("source_index")
        if type(index) is int and index not in sources:
            sources.append(index)
    return {**trace, "decision": "answer", "reason": "all_facets_fate_verified", "sources": sources}



def exact_identifier_source_indexes(question, corpus):
    """Corpus lines that carry the question's exact identifier signal ids.

    Match is by precise ``sig_`` of each coded token — not fuzzy text ratio.
    A near-name (Unit-34 vs Unit-34X) has a different signal id and is excluded.
    """
    q_terms = _identifier_terms(question or "")
    if not q_terms:
        return []
    q_sigs = {identifier_signal_id(term) for term in q_terms}
    found = []
    for index, line in enumerate(corpus or []):
        line_sigs = {identifier_signal_id(term) for term in _identifier_terms(line)}
        if q_sigs.issubset(line_sigs):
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


def completion_resolved(completion) -> bool:
    """True when Fate evidence-completion 补齐 selected usable sources."""
    if not isinstance(completion, dict):
        return False
    sources = completion.get("sources")
    return completion.get("decision") == "answer" and isinstance(sources, list) and bool(sources)


def weak_but_large_structure(fuzzy_analysis, choice_signals=None) -> bool:
    """Weak/ambiguous winners, but a large complementary structure for 补齐.

    Individual peaks are not decisive (fuzzy field), yet complements / basins /
    multi-signal composition give Fate enough structure to complete evidence.
    """
    choice = choice_signals if isinstance(choice_signals, dict) else {}
    # Field-native contrast basins are the same kind of weak-but-large
    # structure: complementary windows widen the evidence pool for Fate 补齐.
    # They never authorize an answer or rename a label on their own.
    contrast = choice.get("contrast_basins") or {}
    if isinstance(contrast, dict):
        for item in contrast.values():
            if not isinstance(item, dict):
                continue
            windows = item.get("windows") or []
            if item.get("complementary") and len(windows) >= 2:
                return True
    fuzzy = fuzzy_analysis or {}
    if not fuzzy.get("is_fuzzy"):
        pre = choice.get("fuzzy")
        fuzzy = pre or fuzzy
    if not isinstance(fuzzy, dict) or not fuzzy.get("is_fuzzy"):
        return False
    complements = list(fuzzy.get("complement_indexes") or [])
    gravity = fuzzy.get("gravity") or {}
    basins = list(gravity.get("basins") or [])
    reasons = set((fuzzy.get("field") or {}).get("reasons") or [])
    signals = list(fuzzy.get("signals") or [])
    if len(complements) >= 2:
        return True
    if gravity.get("domination_averted"):
        return True
    if len(basins) >= 2:
        return True
    structure = {
        "multi_signal_composition", "close_top_signals", "requested_evidence_composition",
        "high_signal_entropy", "choice_field_ambiguous", "low_winner_ratio",
    }
    return bool(structure.intersection(reasons) and len(signals) >= 3)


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
    # Winner group indexes first (priority answer span); then other authorized lines.
    chosen = []
    for facet in (verification or {}).get("facets") or []:
        if facet.get("decision") != "answer":
            continue
        for index in list(facet.get("winner_indexes") or []):
            if type(index) is int and 0 <= index < len(corpus) and index not in chosen:
                chosen.append(index)
        index = facet.get("source_index")
        if type(index) is int and 0 <= index < len(corpus) and index not in chosen:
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
                           fuzzy_analysis=None, multi_strength=None):
    """Fate alone emits. Front stages only check, correct, and supplement.

    verify / organize / release_corrected / 补齐 feed channels into this gate.
    ``require_complete_verification`` marks whether facet verify must be weighed
    as a check — it does not compete with Fate as a second emitter. Choice and
    boost/fuzzy packs are reference routes, not sole withhold authority.
    """
    from valhalla_server.multi_strength import compare_multi_strength, integrate_official_answer

    verification = verification or {}
    completion = completion if isinstance(completion, dict) else {}
    release = dict(release or {})
    corpus = list(corpus or [])
    choice_channel = _choice_channel(choice_signals)
    strength_channel = _joint_strength_channel(choice_signals)
    fuzzy_channel = _fuzzy_channel(fuzzy_analysis)
    # Choice output is an option id, not a requested exact identifier. Its
    # winner/completion pool naturally carries unrelated exact tokens, so the
    # near-name check stays diagnostic there instead of becoming a veto.
    choice_output = bool(choice_channel and choice_channel.get("is_choice"))
    authorized = _authorized_source_indexes(verification, corpus)
    emit_sources = [index for index in (release.get("sources") or []) if type(index) is int]
    completed_sources = [index for index in (completion.get("sources") or []) if type(index) is int]
    similar = _high_similarity_sources(
        question, corpus, list(dict.fromkeys([*emit_sources, *authorized, *completed_sources])),
    )
    distinct = exact_identifier_distinct_indexes(question, corpus)
    if multi_strength is None:
        # Field quality is Fate-engine native; responses optional soft input.
        multi_strength = compare_multi_strength(
            question, corpus,
            line_signals=(choice_signals or {}).get("line_signals") if isinstance(choice_signals, dict) else None,
            choice_signals=choice_signals,
            responses=(completion.get("responses") if isinstance(completion.get("responses"), dict) else None),
        )
    multi_disagreement = bool((multi_strength or {}).get("disagreement") and not (multi_strength or {}).get("supersession"))
    reinforced = bool(completion.get("dual_strength_reinforcement") or completion.get("multi_strength_reinforcement"))
    structure_completed = bool(completion.get("structure_completion"))
    reinforcement_indexes = (
        completion.get("dual_strength_indexes")
        if isinstance(completion.get("dual_strength_indexes"), list)
        else list((multi_strength or {}).get("indexes") or [])
    )
    completed = completion_resolved(completion)
    large_structure = weak_but_large_structure(fuzzy_analysis, choice_signals)
    fate_verified = verification.get("decision") == "answer"
    fate_completion_pass = completed and (reinforced or structure_completed or large_structure or multi_disagreement)
    # Front check: incomplete verify is a channel Fate weighs with supplements.
    front_check = {
        "require_complete_verification": bool(require_complete_verification),
        "fate_verified": fate_verified,
        "thought_recorded": _thought_recorded(release),
        "fate_completion_pass": fate_completion_pass,
        "winner_fate_answered": (
            isinstance(release.get("winner_fate_answer"), dict)
            and release["winner_fate_answer"].get("status") == "answered"
        ),
    }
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
                "structure_completion": structure_completed,
            },
            "model_thought": _thought_recorded(release),
            "high_similarity_sources": similar,
            "dual_strength_indexes": distinct,
            "dual_strength_unresolved": False,
            "dual_strength_reinforcement": reinforced,
            "dual_strength_reinforcement_indexes": reinforcement_indexes,
            "weak_large_structure": large_structure,
            "fate_completion_pass": fate_completion_pass,
            "front_check": front_check,
            "multi_strength": multi_strength,
            "multi_strength_indexes": list((multi_strength or {}).get("indexes") or []),
            "multi_strength_unresolved": multi_disagreement,
            "organized_ids": [item.get("id") for item in (organized or []) if isinstance(item, dict)],
        },
    }

    def finish(decision, reason, *, answer=None, sources=None):
        final["decision"] = decision
        final["reason"] = reason
        if choice_channel:
            final["channels"]["choice_signals"] = choice_channel
        if strength_channel:
            final["channels"]["joint_signal_strength"] = strength_channel
        if fuzzy_channel:
            final["channels"]["fuzzy_signals"] = fuzzy_channel
        payload = {**release, "decision": decision, "reason": reason, "fate_final": final}
        if decision == "answer":
            if answer is not None:
                payload["answer"] = answer
            if sources is not None:
                payload["sources"] = list(sources)
        else:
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
        payload["multi_strength"] = multi_strength
        return payload

    if similar and not choice_output and (
        _thought_recorded(release) or release.get("decision") == "answer"
        or fate_completion_pass or fate_verified
    ):
        return finish("abstain", "high_similarity_near_name")

    # Group-signal high similarity: same withhold family as near-name, for fields.
    adj = (multi_strength or {}).get("field_adjudication") or {}
    if adj.get("similar_groups") and not choice_output and not (fuzzy_analysis or {}).get("is_fuzzy"):
        final["channels"]["group_similarity"] = {
            "similar_groups": True,
            "similar_group_ids": list(adj.get("similar_group_ids") or []),
            "winner_group_id": adj.get("winner_group_id"),
        }
        return finish("abstain", "high_similarity_group_signals")

    integrated = integrate_official_answer(
        question, corpus, verification, completion, release,
        choice_signals=choice_signals, fuzzy_analysis=fuzzy_analysis,
        multi_strength=multi_strength,
        require_complete_verification=require_complete_verification,
        front_check=front_check,
    )
    final["channels"]["fate_integration"] = {
        "decision": integrated.get("decision"),
        "reason": integrated.get("reason"),
        "fuzzy_refine": integrated.get("fuzzy_refine"),
        "n_strong": (multi_strength or {}).get("n_strong"),
        "indexes": (multi_strength or {}).get("indexes"),
        "require_complete_verification": require_complete_verification,
        "fate_verified": fate_verified,
        "fate_completion_pass": fate_completion_pass,
        "front_check": front_check,
    }

    # Fate is the sole emitter. Disagreement / choice / boost-fuzzy reference
    # packs do not withhold alone; integrate decides from determinate content.
    if integrated.get("decision") == "answer":
        sources = list(integrated.get("sources") or completed_sources or authorized or emit_sources)
        return finish(
            "answer",
            integrated.get("reason") or "fate_integrated_answer",
            answer=integrated.get("answer"),
            sources=sources,
        )
    return finish("abstain", integrated.get("reason") or "fate_integrated_abstain")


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
