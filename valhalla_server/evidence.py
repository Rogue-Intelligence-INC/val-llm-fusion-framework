"""Versioned text workspace backed by the real gateway and native engine."""

from datetime import date
from hashlib import sha256
import json
import os
import re
from uuid import uuid4
from typing import Any

from valhalla_server import bound_fate, dialogue_context, internal, model_binding
from valhalla_server.evidence_completion import (
    CANONICAL_RECHECK, candidate_pool, complete, local_answer, local_judge,
    native_responses, prioritize_write_pool,
)
from valhalla_server.fate_combination import isolated_source_signal
from valhalla_server.choice_signals import (
    collect_official_signals,
    finalize_selection_answer_emit,
    infer_choice_options,
    joint_signal_strengthen_enabled,
    process_question_with_llm,
    resolve_judgment_flow,
    sanitize_llm_signal_text,
    supplement_selection_option_answer,
)
from valhalla_server.fate_answer_set import SET_DISCRETE, detect_fate_answer_set
from valhalla_server.fuzzy_signals import analyze_fuzzy_signals
from valhalla_server.fate_coverage import (
    POLICY as VERIFIED_POLICY, decide_official_output,
    review, verify, weak_but_large_structure)
from valhalla_server.multi_strength import compare_multi_strength, multi_strength_indexes
from valhalla_server.pool_nomination import nominate_write_pool_indexes
from valhalla_server.sequence_signals import (
    detect_sequence_structure,
    fate_answer_from_winner_signal,
    sequence_include_indexes,
)
from valhalla_server.fate_feedback import run as run_feedback
from valhalla_server.fate_step_correction import authorized_source_indexes, release_corrected
from valhalla_server.corpus_alignment import corpus_compatible
from valhalla_server.question_facets import facets_disabled, requested_facets
from valhalla_server.hybrid import ABSTAIN_TEXT
from valhalla_server.sessions import SessionKey


INSTANCE = uuid4().hex[:8]


def _require_binding():
    # Official evidence uses exactly one bound model. Do not fall back to
    # internal.infer / a baked engine LM when nothing is bound.
    model_binding.current()


def _structure_option_scores(row) -> dict[str, float] | None:
    """Option values assigned on the Fate structure id field, if available."""
    if not isinstance(row, dict):
        return None
    field = row.get("structure_signal_field")
    if not isinstance(field, dict):
        return None
    assignment = field.get("option_assignment")
    if not isinstance(assignment, dict):
        return None
    scores = assignment.get("scores")
    if not isinstance(scores, dict):
        return None
    # An empty field is an explicit "no discriminative equation" decision;
    # it must not be replaced by a fresh native probe.
    return {str(label): float(value) for label, value in scores.items()}


def _structure_contrast_basins(row) -> dict[str, Any] | None:
    """Complementary contrast windows formed on the Fate structure field.

    This is field-native large structure: it can nominate evidence for Fate 补齐,
    but it never becomes an output-side winner or answer by itself.
    """
    if not isinstance(row, dict):
        return None
    field = row.get("structure_signal_field")
    if not isinstance(field, dict):
        return None
    assignment = field.get("option_assignment")
    if not isinstance(assignment, dict):
        return None
    basins = assignment.get("contrast_basins")
    return dict(basins) if isinstance(basins, dict) else None


def workspace_key(tenant: str, session_id: str, model: str) -> SessionKey:
    # Slash is reserved here. No corresponding model can be materialized by the gateway.
    return SessionKey(tenant, session_id, "evidence/" + model)


def parse_document(body: dict) -> dict:
    document = {}
    for field, limit in (("title", 160), ("version", 64), ("effective_date", 10)):
        value = body.get(field, "")
        if not isinstance(value, str) or len(value.strip()) > limit:
            raise ValueError(f"Invalid {field}.")
        document[field] = value.strip()
    if not document["title"] or not document["version"]:
        raise ValueError("Document title and version are required.")
    if document["effective_date"]:
        value = document["effective_date"]
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError("Use YYYY-MM-DD for the effective date.")
        date.fromisoformat(value)
    text = body.get("text")
    if not isinstance(text, str):
        raise ValueError("Document text is required.")
    lines = [line for line in text.splitlines() if line.strip()]
    # Product default remains 1-100 nonempty lines, each at most 500 characters.
    # Test-only process override (does not change the default product cap):
    # set VALHALLA_TEST_LIFT_INGEST_CAP=1 to lift the 100x500 limit.
    _lift = os.environ.get("VALHALLA_TEST_LIFT_INGEST_CAP", "").strip().lower() in {"1", "true", "yes", "on"}
    if _lift:
        if not lines:
            raise ValueError("Document text is required.")
    elif not 1 <= len(lines) <= 100 or any(len(line) > 500 for line in lines):
        raise ValueError("Use 1–100 nonempty lines, each at most 500 characters.")
    document["lines"] = lines
    canonical = json.dumps(document, ensure_ascii=False, sort_keys=True).encode("utf-8")
    document["revision_id"] = sha256(canonical).hexdigest()
    return document


def status(key: SessionKey) -> dict:
    workspace = internal.store().session(key)
    document = workspace["document"] if workspace else None
    if document:
        signal_layout = document.get("signal_layout")
        document = {field: value for field, value in document.items() if field not in {"lines", "signal_layout"}}
        document["line_count"] = len(workspace["document"]["lines"])
        if signal_layout is not None:
            document["signal_layout_sha256"] = sha256(json.dumps([tag for _, tag in signal_layout]).encode()).hexdigest()
    return {"session_id": key.session_id, "document": document, "gateway_instance": INSTANCE}


def _incubate(lines, config):
    _require_binding()
    session = bound_fate.incubate(lines)
    alignment = corpus_compatible(session.get("corpus"), lines)
    if not alignment.ok:
        raise RuntimeError("Document lines were not preserved in the Fate workspace.")
    return session, alignment


def activate(key: SessionKey, folder: str | None, document: dict, *, signal_order=False) -> dict:
    _require_binding()
    lines = document["lines"]
    config = {}
    if signal_order:
        # This opt-in prototype makes one native patch per distinct line. The
        # canonical input to the native segmenter is ordered by patch identity.
        # The original text and line offsets are retained for every citation.
        ids = {line: isolated_source_signal(_incubate([line], config)[0]) for line in dict.fromkeys(lines)}
        layout = sorted(enumerate(lines), key=lambda item: (ids[item[1]], item[1]))
        document = {**document, "signal_layout": [[original, ids[line]] for original, line in layout]}
        lines = [line for _, line in layout]
    session, alignment = _incubate(lines, config)
    if alignment.reason != "identical":
        document = {**document, "corpus_alignment": alignment.report()}
    internal.store().put_document(key, internal.slim_session(session), document)
    result = status(key)
    info = model_binding.status(optional=True)
    if info:
        result["model_binding"] = info
        result["probe_backend"] = "bound_model"
    return result


def _citation(document, index):
    layout = document.get("signal_layout")
    original, source_signal = layout[index] if layout is not None else (index, None)
    citation = {"text": document["lines"][original], "line": original + 1, "title": document["title"],
                "version": document["version"], "effective_date": document["effective_date"],
                "revision_id": document["revision_id"]}
    if source_signal is not None:
        citation["source_signal_id"] = source_signal
    return citation


def organize_official_evidence(trace, row, session, corpus, question, include_indexes=None,
                               winner_indexes=None, exclude_indexes=None, winner_signal_id=None):
    """Fate-organized official reading pool, including later evidence-completion supplements.

    Winner-signal indexes are placed first in the write/read pool. Losing field
    members in ``exclude_indexes`` stay out (反污染). ``complete()`` may still
    add supplements after the winner. Emission remains gated by release.
    """
    organized = []
    completion = {"status": "not_called"}
    responses = native_responses(row, corpus) if row else {}
    if not responses and not include_indexes and not winner_indexes:
        return organized, completion
    primary_sources = list(winner_indexes or []) + [
        index for index in authorized_source_indexes(trace, corpus)
        if index not in set(winner_indexes or [])
    ]
    organized = candidate_pool(
        row, session or {}, corpus, responses or {},
        {"sources": primary_sources},
        include_indexes=include_indexes,
        winner_indexes=winner_indexes,
        exclude_indexes=exclude_indexes,
        winner_signal_id=winner_signal_id,
    )
    try:
        selection = complete(
            row, session or {}, corpus, question,
            judge=local_judge, recheck=CANONICAL_RECHECK, synthesize=False,
            include_indexes=include_indexes,
            winner_indexes=winner_indexes,
            exclude_indexes=exclude_indexes,
            winner_signal_id=winner_signal_id,
        )
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        return organized, {"status": "unavailable", "error_type": type(exc).__name__}
    completion = {
        "status": "called",
        "decision": selection.get("decision"),
        "reason": selection.get("reason"),
        "sources": selection.get("sources") if isinstance(selection.get("sources"), list) else [],
        "judge_called": selection.get("judge_called"),
        "judge_attempts": selection.get("judge_attempts"),
    }
    have = {item.get("id") for item in organized}
    for index in completion["sources"]:
        if type(index) is int and 0 <= index < len(corpus) and index not in have:
            if exclude_indexes and index in set(exclude_indexes):
                continue
            organized.append({
                "id": index,
                "text": corpus[index],
                "method": "evidence_completion_supplement",
            })
            have.add(index)
    organized = prioritize_write_pool(
        organized,
        winner_indexes=winner_indexes,
        exclude_indexes=exclude_indexes,
        winner_signal_id=winner_signal_id,
    )
    return organized, completion


def apply_dual_strength_reinforcement(row, session, corpus, question, completion=None):
    """Historical name. Multi-strength 补齐 when two or more strong signals exist.

    Compares any number of strong indexes (not a pair cap). When n_strong >= 2,
    runs ``evidence_completion.complete()`` with those indexes so Fate judges
    after 补齐. Does not apply the old dual-strength ``forward_signal_tie`` gate.
    """
    responses = native_responses(row or {}, corpus) if row else {}
    comparison = compare_multi_strength(question, corpus, responses=responses)
    indexes = list(comparison.get("indexes") or multi_strength_indexes(question, corpus, responses=responses))
    prior = dict(completion) if isinstance(completion, dict) else {"status": "not_called"}
    prior["multi_strength_comparison"] = comparison
    prior["dual_strength_indexes"] = indexes
    # Compare always; 补齐 only when multiple strong lines still disagree
    # without explicit supersession (replaces dual-strength withhold).
    if len(indexes) < 2 or not comparison.get("disagreement") or comparison.get("supersession"):
        prior["dual_strength_reinforcement"] = False
        prior["multi_strength_reinforcement"] = False
        return prior, False
    try:
        selection = complete(
            row or {}, session or {}, corpus, question,
            judge=local_judge, recheck=CANONICAL_RECHECK, synthesize=False,
            include_indexes=indexes,
        )
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        reinforced = {
            **prior,
            "status": "unavailable",
            "error_type": type(exc).__name__,
            "dual_strength_reinforcement": True,
            "multi_strength_reinforcement": True,
            "dual_strength_indexes": indexes,
        }
        return reinforced, True
    reinforced = {
        "status": "called",
        "decision": selection.get("decision"),
        "reason": selection.get("reason"),
        "sources": selection.get("sources") if isinstance(selection.get("sources"), list) else [],
        "judge_called": selection.get("judge_called"),
        "judge_attempts": selection.get("judge_attempts"),
        "dual_strength_reinforcement": True,
        "multi_strength_reinforcement": True,
        "dual_strength_indexes": indexes,
        "multi_strength_comparison": comparison,
    }
    return reinforced, True


def apply_structure_completion(row, session, corpus, question, completion=None,
                               fuzzy_analysis=None, choice_signals=None):
    """Weak signals with a large structure: Fate 补齐 before the final gate.

    Fuzzy complements and field-native contrast basins only nominate the pool;
    ``complete()`` selects sources. The basin never renames or locks a winner.
    Dual-strength 补强 already covers the exact-entity conflict case.
    """
    prior = dict(completion) if isinstance(completion, dict) else {"status": "not_called"}
    prior.setdefault("structure_completion", False)
    if prior.get("dual_strength_reinforcement") or prior.get("multi_strength_reinforcement"):
        return prior, False
    comparison = prior.get("multi_strength_comparison")
    if isinstance(comparison, dict):
        if comparison.get("supersession"):
            # Explicit supersession already resolved the multi-strong set; no structure 补齐.
            return prior, False
        if comparison.get("n_strong") == 1 and not comparison.get("disagreement"):
            # Single strong exact line already selected; do not re-complete as structure.
            return prior, False
    if not weak_but_large_structure(fuzzy_analysis, choice_signals):
        return prior, False
    indexes = [
        index for index in ((fuzzy_analysis or {}).get("complement_indexes") or [])
        if type(index) is int and 0 <= index < len(corpus or [])
    ]
    basins = (choice_signals or {}).get("contrast_basins") if isinstance(choice_signals, dict) else None
    for item in (basins or {}).values():
        if not isinstance(item, dict) or not item.get("complementary"):
            continue
        for index in item.get("line_indexes") or []:
            if type(index) is int and 0 <= index < len(corpus or []) and index not in indexes:
                indexes.append(index)
    responses = native_responses(row or {}, corpus) if row else {}
    include = [(index, "fuzzy_complement_signal") for index in indexes]
    include.extend(sequence_include_indexes(
        detect_sequence_structure(question, corpus), responses, corpus=corpus,
    ))
    if not include:
        # Large structure without explicit complements: still re-complete on the
        # current pool so judgment sees a post-补齐 picture.
        include = None
    try:
        selection = complete(
            row or {}, session or {}, corpus, question,
            judge=local_judge, recheck=CANONICAL_RECHECK, synthesize=False,
            include_indexes=include,
        )
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        out = {
            **prior,
            "status": "unavailable",
            "error_type": type(exc).__name__,
            "structure_completion": True,
            "structure_indexes": [item[0] if isinstance(item, (tuple, list)) else item
                                 for item in (include or [])],
        }
        return out, True
    out = {
        "status": "called",
        "decision": selection.get("decision"),
        "reason": selection.get("reason"),
        "sources": selection.get("sources") if isinstance(selection.get("sources"), list) else [],
        "judge_called": selection.get("judge_called"),
        "judge_attempts": selection.get("judge_attempts"),
        "dual_strength_reinforcement": False,
        "structure_completion": True,
        "structure_indexes": [item[0] if isinstance(item, (tuple, list)) else item
                             for item in (include or [])],
    }
    return out, True


def _merge_reinforcement_sources(organized, corpus, completion):
    have = {item.get("id") for item in organized or [] if isinstance(item, dict)}
    merged = list(organized or [])
    for index in list(completion.get("sources") or []) + list(completion.get("dual_strength_indexes") or []):
        if type(index) is int and 0 <= index < len(corpus) and index not in have:
            method = ("evidence_completion_supplement"
                      if index in (completion.get("sources") or []) else "multi_strength_signal")
            merged.append({"id": index, "text": corpus[index], "method": method})
            have.add(index)
    return merged


def apply_winner_fate_answer(question, corpus, release, multi_strength, organized=None,
                            fuzzy_analysis=None, choice_signals=None):
    """Lock the set-individual path; emit from Fate + LLM process signals (no Writer).

    Flow lock keeps one stream (add evidence inside; no Ginsburg→China swap).
    Discrete sets prefer LLM/content rating; field label is fallback only.
    """
    del fuzzy_analysis  # reserved: similar-group skip uses adjudication only
    release = dict(release or {})
    multi_strength = multi_strength if isinstance(multi_strength, dict) else {}
    adj = multi_strength.get("field_adjudication") or {}
    energy_field = multi_strength.get("energy_field") or {}
    winner_indexes = [
        index for index in (adj.get("winner_indexes") or [])
        if type(index) is int and 0 <= index < len(corpus or [])
    ]
    winner_signal_id = adj.get("winner_signal_id") or adj.get("winner_group_id")
    winner_label = adj.get("winner_label") or energy_field.get("winner_label")
    selection_field = adj.get("kind") == "selection_option_field"
    field_member_set = {
        index for index in (energy_field.get("ranked_indexes") or [])
        if type(index) is int
    }
    # Decisive multi-group field contest (or anti-contamination). Skip lone
    # false-positive sequences so needle tasks are not rewritten away.
    n_groups = adj.get("n_groups") or energy_field.get("n_groups") or 0
    if not winner_signal_id or adj.get("similar_groups"):
        return release, False
    if not winner_indexes and not (selection_field and winner_label):
        return release, False
    if not selection_field and not adj.get("anti_contamination") and n_groups < 2:
        return release, False
    if selection_field and n_groups < 2:
        return release, False

    # Prior flow from earlier thought sources — judgment may not swap streams.
    prior_thought = (release.get("model_thought") or "").strip()
    prior_sources: list[int] = []
    for index in (release.get("sources") or []):
        if type(index) is int and 0 <= index < len(corpus or []):
            prior_sources.append(index)
    for step in release.get("steps") or []:
        if not isinstance(step, dict) or step.get("action") != "model_thought":
            continue
        for index in step.get("sources") or []:
            if type(index) is int and 0 <= index < len(corpus or []) and index not in prior_sources:
                prior_sources.append(index)
    flow = resolve_judgment_flow(
        energy_field=energy_field,
        prior_sources=prior_sources or None,
        corpus_size=len(corpus or []),
    )
    if selection_field:
        # One comparison field for identity: the label comes from the
        # adjudicated option signal. Prior-flow indexes still lock which
        # evidence may be cited; they never rename the label.
        flow_indexes = [
            index for index in (flow.get("indexes") or adj.get("judgment_flow_indexes") or [])
            if type(index) is int and 0 <= index < len(corpus or [])
        ] or list(winner_indexes)
        flow_label = winner_label
    else:
        flow_indexes = list(winner_indexes)
        flow_label = winner_label
    flow_set = set(flow_indexes)

    # Structural readouts (numbered / assign) may supply set-style answers.
    _STRUCTURAL_ANSWER_READOUTS = frozenset({
        "numbered_frequency_readout",
        "assign_chain_readout",
    })
    readout = fate_answer_from_winner_signal(energy_field, corpus)
    raw_hint = (readout.get("answer") or "").strip() if readout.get("ok") else ""
    path_hint = ""
    if (
        readout.get("ok")
        and readout.get("method") in _STRUCTURAL_ANSWER_READOUTS
        and raw_hint
    ):
        path_hint = raw_hint
    if selection_field:
        path_hint = ""
    release = {
        **release,
        "winner_signal_id": winner_signal_id,
        "winner_path": {
            "kind": "winner_signal_selection",
            "signal_id": winner_signal_id,
            "winner_indexes": list(winner_indexes),
            "judgment_flow_indexes": list(flow_indexes),
            "judgment_flow_label": flow_label,
            "flow_lock": flow.get("reason"),
            "winner_label": flow_label if selection_field else winner_label,
            "readout_hint": path_hint or None,
            "readout_method": (
                readout.get("method")
                if path_hint
                else (readout.get("method") if selection_field else None)
            ),
            "answers": False,
            "selection_option_answers": bool(selection_field),
        },
    }

    def _path_only(status, **extra):
        # Selection succeeded; Writer did not. Keep prior thought for Fate integrate.
        return {
            **release,
            "winner_signal_id": winner_signal_id,
            "sources": list(flow_indexes) or list(winner_indexes) or list(release.get("sources") or []),
            "winner_fate_answer": {
                "status": status,
                "signal_id": winner_signal_id,
                "answers": False,
                "path_only": True,
                **extra,
            },
        }, False

    # Write pool = locked set-individual flow only (may add in-flow organized lines).
    raw_pool = [{
        "id": index,
        "text": corpus[index],
        "score": 1.0,
        "method": "winner_signal",
        "signal_id": winner_signal_id,
    } for index in flow_indexes]
    for item in organized or []:
        if not isinstance(item, dict) or type(item.get("id")) is not int:
            continue
        index = item["id"]
        if index in flow_set or (not selection_field and not adj.get("anti_contamination")):
            if selection_field and index not in flow_set:
                continue  # never add off-flow evidence into a locked selection stream
            raw_pool.append(item)
    pool = prioritize_write_pool(
        raw_pool,
        winner_indexes=flow_indexes,
        exclude_indexes=[
            index for index in field_member_set if index not in flow_set
        ] if (selection_field or adj.get("anti_contamination")) else None,
        winner_signal_id=winner_signal_id,
    )
    if not pool and not flow_indexes:
        return _path_only("path_selected", winner_label=flow_label)

    signals = choice_signals if isinstance(choice_signals, dict) else {}
    llm_probe = signals.get("llm_probe") if isinstance(signals.get("llm_probe"), dict) else {}
    llm_draft = sanitize_llm_signal_text(llm_probe.get("answer_draft"))
    llm_leading = llm_probe.get("leading")
    if isinstance(llm_leading, str) and sanitize_llm_signal_text(llm_leading) == "":
        llm_leading = None
    prior_thought = sanitize_llm_signal_text(prior_thought)
    # No Writer: real draft / thought only — schema placeholders never become answers.
    process_answer = llm_draft or prior_thought
    process_status = "llm_process" if llm_draft else ("prior_thought" if prior_thought else "empty")
    # Flow lock: only in-flow organized / prior sources (LLM does not cite off-flow).
    process_sources = [
        index for index in list(prior_sources) + list(flow_indexes)
        if type(index) is int and index in flow_set
    ]
    for item in pool:
        if isinstance(item, dict) and type(item.get("id")) is int and item["id"] in flow_set:
            if item["id"] not in process_sources:
                process_sources.append(item["id"])
    stream_swapped = False

    if selection_field:
        answer = process_answer
        if llm_leading and not answer and llm_leading == winner_label:
            options = signals.get("options") if isinstance(signals.get("options"), dict) else None
            if not options:
                options = infer_choice_options(question, corpus)
            from valhalla_server.choice_signals import answer_text_for_option_label
            answer = answer_text_for_option_label(str(llm_leading).strip(), options, fallback=str(llm_leading))
    else:
        answer = path_hint or process_answer
    selection_supplement = None
    if selection_field:
        options = signals.get("options") if isinstance(signals.get("options"), dict) else None
        if not options:
            options = infer_choice_options(question, corpus)
        answer, selection_supplement = supplement_selection_option_answer(
            answer=answer,
            thought=prior_thought or llm_draft or None,
            options=options,
            winner_label=flow_label,
            llm_ref=None,
        )
    answer = sanitize_llm_signal_text(answer)
    if not answer:
        return _path_only(process_status or "empty")
    ordered: list[int] = []
    for index in list(prior_sources) + list(process_sources) + list(flow_indexes):
        if type(index) is int and index in flow_set and index not in ordered:
            ordered.append(index)
    if not ordered:
        ordered = list(flow_indexes) or list(winner_indexes)
    thought = prior_thought or llm_draft or answer
    return {
        **release,
        "decision": "answer",
        "answer": answer,
        "sources": ordered,
        "model_thought": thought,
        "winner_signal_id": winner_signal_id,
        "winner_fate_answer": {
            "status": "answered",
            "signal_id": winner_signal_id,
            "sources": ordered,
            "method": (
                selection_supplement
                if selection_supplement
                else (
                    "valhalla_correct_on_winner_path" if path_hint and not selection_field
                    else "llm_process_on_fate_path"
                )
            ),
            "writer_status": "cancelled",
            "process_status": process_status,
            "path_hint_used": bool(path_hint) and not selection_field,
            "selection_option_supplemented": bool(selection_supplement),
            "label_locked": False,
            "flow_lock": flow.get("reason"),
            "judgment_flow_label": flow_label,
            "stream_swap_rejected": bool(stream_swapped),
        },
    }, True


def _ask_fate_verified(result, key, workspace, corpus, config, question, facets, api_review, api_feedback,
                       require_complete_verification=True):
    session, document = workspace["engine"], workspace["document"]
    _require_binding()
    # Temporary test switch: close the facet split/withhold gate for replay.
    if facets_disabled():
        require_complete_verification = False
    info = model_binding.status(optional=True)
    if info:
        result["model_binding"] = info
        result["probe_backend"] = "bound_model"

    saved = {"row": None, "session": None}

    def probe(current, expected):
        def read(text):
            sidecar = {}
            if expected is corpus or expected == corpus:
                sidecar = {"session_key": key, "store": internal.store()}
            row, returned = bound_fate.infer_question(current, text, **sidecar)
            if not corpus_compatible(returned.get("corpus"), expected).ok:
                raise OSError("Fate probe changed the active evidence")
            marked = model_binding.mark_engine_probe(row)
            # Keep the workspace-corpus probe used for official fusion, not a
            # reverse incubation over short control phrases.
            if expected is corpus or expected == corpus:
                if saved["row"] is None or text == question:
                    saved["row"] = marked
                    saved["session"] = returned
            return marked, returned
        return read

    reverse_probes = {}

    def reverse(references):
        key = tuple(references)
        if key not in reverse_probes:
            current = internal.slim_session(_incubate(references, config)[0])
            reverse_probes[key] = probe(current, references)
        return lambda text: reverse_probes[key](text)[0]

    trace = verify(question, facets, corpus, probe(session, corpus), reverse)
    if api_feedback is None:
        trace["api_review"] = review(trace, question, corpus, CANONICAL_RECHECK if api_review else None)
    else:
        def feedback_probe(state, text, additions):
            corpus = list((state or {}).get("corpus") or [])
            corpus.extend(list(additions or ()))
            return bound_fate.infer_question(bound_fate.incubate(corpus), text)

        feedback_trace, checkpoint = run_feedback(
            trace, session, corpus, question, document["revision_id"], workspace.get("feedback", {}),
            api_feedback, feedback_probe, local_answer)
        if checkpoint is not None:
            feedback_trace["checkpoint_saved"] = internal.store().put_feedback(key, workspace, checkpoint)
        trace["api_feedback"] = feedback_trace
    trace["question"] = question
    saved_row = saved.get("row") or {}
    if saved_row.get("structure_signal_field"):
        trace["structure_signal_field"] = saved_row["structure_signal_field"]
    responses = native_responses(saved_row, corpus)
    # Fate passive answer-set → LLM process (all questions) → signalize. No looks_like / Writer.
    pre = trace.get("pre_verify_joint_signals") or {}
    early_llm_probe = (
        pre.get("llm_probe")
        if isinstance(pre.get("llm_probe"), dict)
        else (trace.get("pre_verify_llm_probe") if isinstance(trace.get("pre_verify_llm_probe"), dict) else None)
    )
    options_early = infer_choice_options(question, corpus)
    answer_set = detect_fate_answer_set(
        question, corpus, responses=responses, options_seed=options_early,
    )
    trace["fate_answer_set"] = {
        k: answer_set.get(k)
        for k in (
            "set_kind", "confidence", "complementarity", "n_peaks", "n_strong",
            "n_sequence_groups", "member_indexes", "formula", "needs_llm_process",
        )
    }
    early_probe_ok = isinstance(early_llm_probe, dict) and early_llm_probe.get("ok")
    if answer_set.get("needs_llm_process") and not early_probe_ok:
        try:
            early_llm_probe = process_question_with_llm(
                question,
                corpus,
                responses,
                complete=model_binding.complete,
                options=options_early,
                answer_set=answer_set,
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            early_llm_probe = {"ok": False, "error": "answer_set_llm_process_unavailable"}
        trace["pre_verify_llm_probe"] = early_llm_probe
        if isinstance(pre, dict):
            trace["pre_verify_joint_signals"] = {**pre, "llm_probe": early_llm_probe}
    llm_thought = ""
    if isinstance(early_llm_probe, dict) and early_llm_probe.get("ok"):
        llm_thought = sanitize_llm_signal_text(early_llm_probe.get("answer_draft"))
        if not llm_thought and early_llm_probe.get("leading"):
            llm_thought = sanitize_llm_signal_text(early_llm_probe.get("leading"))
    if not llm_thought and isinstance(saved_row, dict):
        structure = saved_row.get("structure_signal_field")
        if isinstance(structure, dict):
            assignment = structure.get("answer_assignment")
            if isinstance(assignment, dict) and isinstance(assignment.get("answer"), str):
                llm_thought = sanitize_llm_signal_text(assignment["answer"])
    early_choice = collect_official_signals(
        question=question,
        corpus=corpus,
        responses=responses,
        thought=llm_thought or None,
        llm_probe=early_llm_probe if isinstance(early_llm_probe, dict) else None,
        option_fate_scores=_structure_option_scores(saved_row),
    )
    # Field adjudication before the write pool so winner-signal priority is baked in.
    early_multi = compare_multi_strength(
        question, corpus, responses=responses, choice_signals=early_choice,
    )
    early_adj = early_multi.get("field_adjudication") or {}
    early_field = early_multi.get("energy_field") or {}
    # One global winner path: field_adjudication (options, modules, or sequence).
    winner_indexes = list(early_adj.get("winner_indexes") or [])
    winner_signal_id = early_adj.get("winner_signal_id") or early_adj.get("winner_group_id")
    module_meta = (
        early_field.get("module_energy")
        if isinstance(early_field, dict) and isinstance(early_field.get("module_energy"), dict)
        else {}
    )
    exclude_indexes = None
    if early_adj.get("anti_contamination") and winner_indexes:
        exclude_indexes = [
            index for index in (early_field.get("ranked_indexes") or [])
            if type(index) is int and index not in set(winner_indexes)
        ]
    extra = []
    if joint_signal_strengthen_enabled():
        for index in pre.get("strengthen_indexes") or []:
            extra.append((index, "joint_signal_strengthen"))
    for index in (pre.get("fuzzy") or {}).get("complement_indexes") or []:
        extra.append((index, "fuzzy_complement_signal"))
    include_indexes = nominate_write_pool_indexes(
        question, corpus, responses,
        choice_signals=early_choice,
        extra_includes=extra,
    )
    if exclude_indexes:
        blocked = set(exclude_indexes)
        include_indexes = [
            item for item in include_indexes
            if (item[0] if isinstance(item, (tuple, list)) else item) not in blocked
        ]
    organized, completion = organize_official_evidence(
        trace, saved.get("row") or {}, saved.get("session") or session, corpus, question,
        include_indexes=include_indexes or None,
        winner_indexes=winner_indexes or None,
        exclude_indexes=exclude_indexes,
        winner_signal_id=winner_signal_id,
    )
    trace["evidence_completion"] = completion
    trace["write_pool_priority"] = {
        "winner_indexes": winner_indexes,
        "winner_signal_id": winner_signal_id,
        "exclude_indexes": list(exclude_indexes or []),
        "anti_contamination": bool(early_adj.get("anti_contamination")),
        "adjudication_kind": early_adj.get("kind"),
        "sequence_kind": early_field.get("sequence_kind"),
        "module_energy": module_meta if isinstance(module_meta, dict) else {},
        "pool_nomination": [
            {"index": item[0], "method": item[1]}
            for item in include_indexes
            if isinstance(item, (tuple, list)) and len(item) == 2
        ],
        "early_choice": {
            "is_choice": bool(early_choice.get("is_choice")),
            "option_only": bool(early_choice.get("option_only")),
            "n_option_groups": len(early_choice.get("option_groups") or []),
            "fate_set_kind": answer_set.get("set_kind"),
            "llm_process_ok": bool(
                isinstance(early_llm_probe, dict) and early_llm_probe.get("ok")
            ),
            "llm_process_phase": (
                early_llm_probe.get("phase")
                if isinstance(early_llm_probe, dict)
                else None
            ),
        },
    }

    # Writer cancelled: release carries LLM process draft as model_thought signal only.
    auth_sources = list(winner_indexes) or list(authorized_source_indexes(trace, corpus))
    if not auth_sources and organized:
        auth_sources = [
            item.get("id") for item in organized
            if isinstance(item, dict) and type(item.get("id")) is int
        ]
    release = {
        "decision": "answer" if llm_thought else "abstain",
        "answer": llm_thought,
        "sources": auth_sources,
        "steps": [{
            "action": "llm_process_signal",
            "answer": llm_thought,
            "decision": "complete" if llm_thought else "abstain",
            "sources": auth_sources,
            "phase": "fate_set_llm_process",
            "set_kind": answer_set.get("set_kind"),
        }],
        "reason": "llm_process_signal" if llm_thought else "llm_process_empty",
        "model_thought": llm_thought,
        "writer_cancelled": True,
    }
    if require_complete_verification and trace.get("decision") != "answer":
        release = {
            **release,
            "decision": "abstain",
            "answer": "",
            "reason": trace.get("reason") or "one_or_more_facets_unverified",
        }
    # Multi-strength 补齐 when two or more strong signals exist; Fate judges after.
    # Winner 反污染 already selected the path — do not re-open losing probe lines.
    reinforced = False
    if not (winner_indexes and early_adj.get("anti_contamination")):
        completion, reinforced = apply_dual_strength_reinforcement(
            saved.get("row") or {}, saved.get("session") or session, corpus, question, completion,
        )
        if reinforced:
            organized = _merge_reinforcement_sources(organized, corpus, completion)
    trace["evidence_completion"] = completion
    # Fate is the last authority: unify verify, joint supplement, thought,
    # high-similarity, dual-strength, and 补强, then decide what is emitted.
    thought = release.get("model_thought") or llm_thought or ""
    options = options_early if options_early.get("options") else infer_choice_options(question, corpus)
    llm_probe = (
        early_llm_probe
        if isinstance(early_llm_probe, dict)
        else (
            trace.get("pre_verify_llm_probe")
            or (trace.get("pre_verify_joint_signals") or {}).get("llm_probe")
        )
    )
    # Refresh LLM process only if Fate set needs it and early miss.
    probe_ok = isinstance(llm_probe, dict) and llm_probe.get("ok")
    if answer_set.get("needs_llm_process") and not probe_ok:
        try:
            scores = native_responses(saved.get("row") or {}, corpus)
            llm_probe = process_question_with_llm(
                question, corpus, scores, complete=model_binding.complete,
                options=options, answer_set=answer_set,
            )
            if isinstance(llm_probe, dict) and llm_probe.get("ok"):
                thought = sanitize_llm_signal_text(llm_probe.get("answer_draft")) or sanitize_llm_signal_text(thought)
                real_answer = thought or sanitize_llm_signal_text(release.get("answer"))
                release = {**release, "model_thought": thought, "answer": real_answer}
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            llm_probe = {"ok": False, "error": "answer_set_llm_process_unavailable"}
    signals = collect_official_signals(
        question=question,
        corpus=corpus,
        responses=native_responses(saved.get("row") or {}, corpus),
        thought=thought,
        llm_probe=llm_probe if isinstance(llm_probe, dict) else None,
        option_fate_scores=_structure_option_scores(saved.get("row") or {}),
        contrast_basins=_structure_contrast_basins(saved.get("row") or {}),
    )
    fuzzy = analyze_fuzzy_signals(question=question, choice_signals=signals, line_signals=signals.get("line_signals"))
    # Weak-but-large-structure: Fate 补齐 after LLM process, then adjudicate.
    if not reinforced and not (winner_indexes and early_adj.get("anti_contamination")):
        completion, structured = apply_structure_completion(
            saved.get("row") or {}, saved.get("session") or session, corpus, question,
            completion, fuzzy, signals,
        )
        if structured:
            organized = _merge_reinforcement_sources(organized, corpus, completion)
            trace["evidence_completion"] = completion
    # Integrated energy field + multi-strong compare (structural mass adjudication).
    ask_responses = native_responses(saved.get("row") or {}, corpus)
    if isinstance(completion, dict):
        completion = {**completion, "responses": ask_responses}
    multi_strength = compare_multi_strength(
        question, corpus, responses=ask_responses, choice_signals=signals,
    )
    # Path lock + LLM process signals on the set-individual flow (Writer cancelled).
    release, winner_answered = apply_winner_fate_answer(
        question, corpus, release, multi_strength,
        organized=organized, fuzzy_analysis=fuzzy, choice_signals=signals,
    )
    if winner_answered:
        completion = {
            **(completion if isinstance(completion, dict) else {}),
            "winner_fate_answer": release.get("winner_fate_answer"),
            "sources": list(release.get("sources") or []),
            "answer": release.get("answer"),
            "decision": "answer",
        }
        trace["evidence_completion"] = completion
    release = decide_official_output(
        question, corpus, trace, completion, release,
        require_complete_verification=require_complete_verification,
        organized=organized or None,
        choice_signals=signals,
        fuzzy_analysis=fuzzy,
        multi_strength=multi_strength,
    )
    # Emit: map back to the question's option id (A/B/C/D/…) and LLM-explain
    # why-option / why-answer — skipped when Fate withholds (not required to answer).
    sel_options = signals.get("options") if isinstance(signals.get("options"), dict) else options
    discrete_set = (
        answer_set.get("set_kind") == SET_DISCRETE
        or (isinstance(signals, dict) and (signals.get("is_choice") or signals.get("option_only")))
        or len(list((sel_options or {}).get("options") or [])) >= 2
    )
    if discrete_set:
        late_adj = (multi_strength.get("field_adjudication") or {}) if isinstance(multi_strength, dict) else {}
        flow_label = (
            late_adj.get("winner_label")
            or (release.get("winner_path") or {}).get("judgment_flow_label")
            or late_adj.get("judgment_flow_label")
        )
        flow_indexes = list(
            (release.get("winner_path") or {}).get("judgment_flow_indexes")
            or late_adj.get("judgment_flow_indexes")
            or late_adj.get("winner_indexes")
            or winner_indexes
            or release.get("sources")
            or []
        )
        fin = finalize_selection_answer_emit(
            decision=release.get("decision") or "abstain",
            answer=release.get("answer"),
            question=question,
            options=sel_options,
            corpus=corpus,
            winner_indexes=flow_indexes,
            thought=(release.get("model_thought") or thought or "").strip() or None,
            winner_label=flow_label,
            llm_ref=None,
            complete=model_binding.complete if release.get("decision") == "answer" else None,
        )
        release = {
            **release,
            "answer": fin.get("answer") if release.get("decision") == "answer" else release.get("answer"),
            "selection_finalize": fin,
        }
        if release.get("decision") == "answer" and isinstance(release.get("winner_fate_answer"), dict):
            release = {
                **release,
                "winner_fate_answer": {
                    **release["winner_fate_answer"],
                    "selection_option_id": fin.get("label"),
                    "selection_explained": bool(fin.get("explained")),
                    "method": fin.get("reason") or release["winner_fate_answer"].get("method"),
                },
            }
    trace["step_correction"] = release
    trace["fate_final"] = release.get("fate_final") or {"authority": "fate", "policy": VERIFIED_POLICY}
    result.update(
        reason=trace["reason"],
        verify_reason=trace.get("reason"),
        fate_coverage=trace,
        step_correction=release,
        model_thought=release.get("model_thought") or next(
            (
                step.get("answer") for step in release.get("steps") or []
                if step.get("action") in {"model_thought", "llm_process_signal"}
            ),
            "",
        ),
        fate_answer_set=trace.get("fate_answer_set"),
        writer_cancelled=True,
        question_facets=list(facets),
        engine_decision=trace.get("engine_decision"),
        engine_reason=trace.get("engine_reason"),
        choice_signals=release.get("choice_signals") or signals,
        joint_signal_strength=release.get("joint_signal_strength") or {
            "flag": "VALHALLA_TEST_JOINT_SIGNAL_STRENGTHEN",
            "joint_signal_strengthen": signals.get("joint_signal_strengthen"),
            "line_signals": list(signals.get("line_signals") or [])[:16],
            "strengthen_indexes": list(signals.get("strengthen_indexes") or []),
            "llm_probe": signals.get("llm_probe"),
        },
        fuzzy_signals=release.get("fuzzy_signals") or fuzzy,
        selection_finalize=release.get("selection_finalize"),
    )
    if isinstance(release.get("usage"), dict):
        result["usage"] = release["usage"]

    if release["decision"] == "answer":
        citations = [_citation(document, index) for index in release["sources"]]
        result.update(decision="answer", reason=release["reason"], answer=release["answer"],
                      citation=citations[0], citations=citations)
    else:
        # Fate decided to withhold. Do not keep a pre-release or revoked thought.
        result.update(decision="abstain", reason=release["reason"],
                      answer=release.get("answer") or ABSTAIN_TEXT)
    return result


def ask(key: SessionKey, folder: str | None, question: str, *, facets=(), api_review=False, api_feedback=None) -> dict:
    _require_binding()
    workspace = internal.store().session(key)
    result = {**status(key), "answer": ABSTAIN_TEXT, "decision": "abstain", "citation": None,
              "reason": "no_document", "engine_decision": None, "engine_reason": None,
              "question_context_lines": 0}
    if workspace is None:
        return result
    document = workspace["document"]
    layout = document.get("signal_layout")
    original_lines = document["lines"]
    engine_lines = [original_lines[i] for i, _ in layout] if layout is not None else original_lines
    token, detected = dialogue_context.begin_turn(key, question)
    answer_result = None
    try:
        answer_result = _ask_fate_verified(result, key, workspace, engine_lines, {}, question,
                                          requested_facets(question, facets),
                                          api_review, api_feedback)
        return answer_result
    finally:
        topic_context = dialogue_context.finish_turn(
            token, key, question,
            (answer_result or {}).get("answer") or "", detected,
        )
        if isinstance(answer_result, dict):
            answer_result["topic_context"] = topic_context
