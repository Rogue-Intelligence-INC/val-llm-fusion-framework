"""Versioned text workspace backed by the real gateway and native engine."""

from datetime import date
from hashlib import sha256
import json
import os
import re
from uuid import uuid4

from valhalla_server import bound_fate, internal, model_binding
from valhalla_server.evidence_completion import (
    CANONICAL_RECHECK, candidate_pool, complete, local_answer, local_judge,
    native_responses, prioritize_write_pool,
)
from valhalla_server.fate_combination import isolated_source_signal
from valhalla_server.choice_signals import (
    answer_text_for_option_label,
    collect_official_signals,
    infer_choice_options,
    joint_signal_strengthen_enabled,
    leading_option_from_text,
    llm_judgment_strong_reference,
    looks_like_selection_question,
    run_choice_probe,
)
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


def apply_structure_completion(row, session, corpus, question, completion=None, fuzzy_analysis=None):
    """Weak signals with a large structure: Fate 补齐 before the final gate.

    Complements / basins nominate the pool; ``complete()`` selects sources.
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
    if not weak_but_large_structure(fuzzy_analysis):
        return prior, False
    indexes = [
        index for index in ((fuzzy_analysis or {}).get("complement_indexes") or [])
        if type(index) is int and 0 <= index < len(corpus or [])
    ]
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
    """Select the winner-signal write path; the bound Writer LLM answers.

    This is a selection path, not a solo Valhalla answerer. Probe scores +
    field adjudication choose ``sig_group_`` / winner indexes; losing field
    members stay out of the pool. Structural readout (numbered / VAR) may
    supply set-style answers. Selection ``winner_label`` is path identity
    only — never copied into the official answer (no label lock).
    Bound LLM probe judgment is strong reference once done: Writer may write
    on the path but must not flip the letter against that judgment.
    Fuzzy / similar-group cases skip this rewrite.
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

    # Path selection metadata (not an answer).
    # Only structural readouts (numbered / assign chains) may supply answer text.
    # Selection option labels are path identity — never the official answer.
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
    # Hard ban: never emit a bare winner_label / option letter as the answer.
    if winner_label and path_hint == str(winner_label).strip():
        path_hint = ""
    if selection_field:
        path_hint = ""
    release = {
        **release,
        "winner_signal_id": winner_signal_id,
        "winner_path": {
            "kind": "winner_signal_selection",
            "signal_id": winner_signal_id,
            "winner_indexes": list(winner_indexes),
            "winner_label": winner_label,
            "readout_hint": path_hint or None,
            "readout_method": (
                readout.get("method")
                if path_hint
                else (readout.get("method") if selection_field else None)
            ),
            "answers": False,
            "label_is_path_only": bool(selection_field or winner_label),
        },
    }

    def _path_only(status, **extra):
        # Selection succeeded; Writer did not. Keep prior thought for Fate integrate.
        return {
            **release,
            "winner_signal_id": winner_signal_id,
            "sources": list(winner_indexes) or list(release.get("sources") or []),
            "winner_fate_answer": {
                "status": status,
                "signal_id": winner_signal_id,
                "answers": False,
                "path_only": True,
                **extra,
            },
        }, False

    # Write pool = selected path only. Writer (bound LLM) produces the answer.
    # Structural path_hint (numbered/assign) may correct form; option labels never answer.
    raw_pool = [{
        "id": index,
        "text": corpus[index],
        "score": 1.0,
        "method": "winner_signal",
        "signal_id": winner_signal_id,
    } for index in winner_indexes]
    if not adj.get("anti_contamination"):
        for item in organized or []:
            if isinstance(item, dict) and type(item.get("id")) is int:
                raw_pool.append(item)
    pool = prioritize_write_pool(
        raw_pool,
        winner_indexes=winner_indexes,
        exclude_indexes=[
            index for index in field_member_set if index not in set(winner_indexes)
        ] if adj.get("anti_contamination") else None,
        winner_signal_id=winner_signal_id,
    )
    if not pool and not winner_indexes:
        # Option label path with no corpus members: selection only; Writer/Fate later.
        return _path_only("path_selected", winner_label=winner_label)

    primary = {
        "sources": list(winner_indexes),
        "answer": "",
    }
    writer_answer = ""
    writer_status = "ok"
    try:
        proposal = local_answer(question, primary, pool, preserve_order=True)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        proposal = None
        writer_status = "unavailable"
        release = {**release, "winner_path": {**(release.get("winner_path") or {}), "writer_error": type(exc).__name__}}
    if isinstance(proposal, dict) and proposal.get("decision") == "complete":
        writer_answer = (proposal.get("answer") or "").strip()
    elif writer_status == "ok":
        writer_status = "abstained" if isinstance(proposal, dict) else "empty"

    # Structural readout may supply set-style answers (cwe/vt). Selection paths
    # take Writer text, then LLM probe strong reference if Writer flipped.
    # Never copy structure winner_label into the official answer.
    if selection_field:
        answer = writer_answer
    else:
        answer = path_hint or writer_answer
    llm_ref_used = False
    if selection_field:
        signals = choice_signals if isinstance(choice_signals, dict) else {}
        options = signals.get("options") if isinstance(signals.get("options"), dict) else None
        if not options:
            options = infer_choice_options(question, corpus)
        llm_ref = signals.get("llm_strong_reference") or llm_judgment_strong_reference(
            llm_probe=signals.get("llm_probe"),
            option_pack=signals.get("option_signals"),
            options=options,
        )
        if llm_ref:
            writer_label = leading_option_from_text(answer or "", options)
            if writer_label != str(llm_ref).strip():
                prior = (release.get("model_thought") or writer_answer or "").strip()
                answer = answer_text_for_option_label(llm_ref, options, fallback=prior or llm_ref)
                llm_ref_used = True
    if winner_label and answer == str(winner_label).strip() and selection_field and not llm_ref_used:
        # Writer echoed only the path letter with no body — keep as Writer output,
        # but never treat it as a Valhalla label lock (path_hint_used stays false).
        pass
    if not answer:
        return _path_only(writer_status or "empty")
    sources = []
    if isinstance(proposal, dict):
        sources = [
            index for index in (proposal.get("sources") or winner_indexes)
            if type(index) is int and index in set(winner_indexes)
        ]
    if not sources:
        sources = list(winner_indexes)
    ordered = list(sources)
    if not adj.get("anti_contamination"):
        for item in organized or []:
            if not isinstance(item, dict):
                continue
            index = item.get("id")
            if (type(index) is not int or index in ordered or index in field_member_set
                    or not (0 <= index < len(corpus))):
                continue
            ordered.append(index)
            if len(ordered) >= 12:
                break
    thought = writer_answer or (release.get("model_thought") or "") or answer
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
                "llm_judgment_strong_reference" if llm_ref_used
                else (
                "valhalla_correct_on_winner_path" if path_hint and not selection_field
                else "writer_on_winner_path"
                )
            ),
            "writer_status": writer_status,
            "path_hint_used": bool(path_hint) and not selection_field,
            "label_locked": False,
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
            row, returned = bound_fate.infer_question(current, text)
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
    responses = native_responses(saved.get("row") or {}, corpus)
    # Thought-free choice signals before organize: selection members + field
    # nomination must enter the first write pool (probe is not the sole gate).
    pre = trace.get("pre_verify_joint_signals") or {}
    early_llm_probe = (
        pre.get("llm_probe")
        if isinstance(pre.get("llm_probe"), dict)
        else (trace.get("pre_verify_llm_probe") if isinstance(trace.get("pre_verify_llm_probe"), dict) else None)
    )
    early_choice = collect_official_signals(
        question=question,
        corpus=corpus,
        responses=responses,
        thought=None,
        llm_probe=early_llm_probe if isinstance(early_llm_probe, dict) else None,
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
        },
    }

    def proposal(question_text, primary, evidence):
        # Official writer sees Fate-organized multi-item evidence with winner
        # signal priority already in pool order. Emission still gated by release.
        prim = dict(primary or {})
        authorized = authorized_source_indexes(trace, corpus)
        if winner_indexes:
            prim["sources"] = list(winner_indexes) + [
                index for index in authorized if index not in set(winner_indexes)
            ]
        elif authorized:
            prim["sources"] = authorized
        pool = prioritize_write_pool(
            list(organized or evidence or []),
            winner_indexes=winner_indexes,
            exclude_indexes=exclude_indexes,
            winner_signal_id=winner_signal_id,
        )
        if not pool:
            pool = list(evidence or [])
        return local_answer(question_text, prim, pool, preserve_order=bool(winner_indexes))

    release = release_corrected(
        trace, corpus, proposal,
        require_complete_verification=require_complete_verification,
        organized=organized or None,
    )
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
    thought = release.get("model_thought") or next(
        (step.get("answer") for step in release.get("steps") or [] if step.get("action") == "model_thought"),
        "",
    )
    options = infer_choice_options(question, corpus)
    llm_probe = trace.get("pre_verify_llm_probe") or (trace.get("pre_verify_joint_signals") or {}).get("llm_probe")
    # Reuse the test-flag pre-verify probe when present. Otherwise, only the
    # bound model thinks on ordinary items; a schema-agnostic joint probe is
    # added when the item looks like a selection-type question.
    probe_ok = isinstance(llm_probe, dict) and llm_probe.get("ok")
    if (looks_like_selection_question(question) or options.get("is_choice")) and not probe_ok:
        try:
            scores = native_responses(saved.get("row") or {}, corpus)
            llm_probe = run_choice_probe(
                question, options, corpus, scores, complete=model_binding.complete,
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            llm_probe = {"ok": False, "error": "choice_probe_unavailable"}
    signals = collect_official_signals(
        question=question,
        corpus=corpus,
        responses=native_responses(saved.get("row") or {}, corpus),
        thought=thought,
        llm_probe=llm_probe if isinstance(llm_probe, dict) else None,
    )
    fuzzy = analyze_fuzzy_signals(question=question, choice_signals=signals, line_signals=signals.get("line_signals"))
    # Weak-but-large-structure: Fate 补齐 after the model thought, then adjudicate.
    # Skip when a contested winner path already excludes losing field members.
    if not reinforced and not (winner_indexes and early_adj.get("anti_contamination")):
        completion, structured = apply_structure_completion(
            saved.get("row") or {}, saved.get("session") or session, corpus, question, completion, fuzzy,
        )
        if structured:
            organized = _merge_reinforcement_sources(organized, corpus, completion)
            trace["evidence_completion"] = completion
    # Structure 补齐 may arrive after the first thought pass left the Writer empty
    # (e.g. choice with option text only in the question). One late Writer call
    # on the post-补齐 pool — still path/evidence write, not a solo Fate answer.
    if not (thought or "").strip() and organized:
        try:
            late_pool = prioritize_write_pool(
                list(organized),
                winner_indexes=winner_indexes,
                exclude_indexes=exclude_indexes,
                winner_signal_id=winner_signal_id,
            ) or list(organized)
            late_primary = {
                "sources": (
                    list(winner_indexes)
                    if winner_indexes
                    else list(authorized_source_indexes(trace, corpus))
                ),
                "answer": "",
            }
            late_draft = local_answer(
                question, late_primary, late_pool, preserve_order=bool(winner_indexes),
            )
        except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError):
            late_draft = None
        if isinstance(late_draft, dict) and late_draft.get("decision") == "complete":
            late_thought = " ".join((late_draft.get("answer") or "").split())
            if late_thought:
                thought = late_thought
                steps = list(release.get("steps") or [])
                steps.append({
                    "action": "model_thought",
                    "answer": late_thought,
                    "raw_answer": late_draft.get("answer") if isinstance(late_draft.get("answer"), str) else "",
                    "decision": late_draft.get("decision"),
                    "sources": (
                        late_draft.get("sources")
                        if isinstance(late_draft.get("sources"), list)
                        else []
                    ),
                    "phase": "post_structure_completion",
                })
                release = {**release, "model_thought": late_thought, "steps": steps}
                signals = collect_official_signals(
                    question=question,
                    corpus=corpus,
                    responses=native_responses(saved.get("row") or {}, corpus),
                    thought=thought,
                    llm_probe=llm_probe if isinstance(llm_probe, dict) else None,
                )
                fuzzy = analyze_fuzzy_signals(
                    question=question, choice_signals=signals, line_signals=signals.get("line_signals"),
                )
    # Integrated energy field + multi-strong compare (structural mass adjudication).
    ask_responses = native_responses(saved.get("row") or {}, corpus)
    if isinstance(completion, dict):
        completion = {**completion, "responses": ask_responses}
    multi_strength = compare_multi_strength(
        question, corpus, responses=ask_responses, choice_signals=signals,
    )
    # Decisive winner signal: Fate writes from that signal's complete content.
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
    trace["step_correction"] = release
    trace["fate_final"] = release.get("fate_final") or {"authority": "fate", "policy": VERIFIED_POLICY}
    result.update(
        reason=trace["reason"],
        verify_reason=trace.get("reason"),
        fate_coverage=trace,
        step_correction=release,
        model_thought=release.get("model_thought") or next(
            (step.get("answer") for step in release.get("steps") or [] if step.get("action") == "model_thought"),
            "",
        ),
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
    return _ask_fate_verified(result, key, workspace, engine_lines, {}, question,
                             requested_facets(question, facets),
                             api_review, api_feedback)
