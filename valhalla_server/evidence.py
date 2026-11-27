"""Versioned text workspace backed by the real gateway and native engine."""

from datetime import date
from hashlib import sha256
import json
import os
import re
from uuid import uuid4

from valhalla_server import bound_fate, internal, model_binding
from valhalla_server.evidence_completion import (CANONICAL_RECHECK, candidate_pool, complete,
                                                local_answer, local_judge, native_responses)
from valhalla_server.fate_combination import isolated_source_signal
from valhalla_server.choice_signals import (
    collect_official_signals,
    infer_choice_options,
    joint_signal_strengthen_enabled,
    looks_like_selection_question,
    run_choice_probe,
)
from valhalla_server.fuzzy_signals import analyze_fuzzy_signals
from valhalla_server.fate_coverage import (
    POLICY as VERIFIED_POLICY, decide_official_output, divergent_dual_strength_indexes,
    review, verify)
from valhalla_server.fate_feedback import run as run_feedback
from valhalla_server.fate_step_correction import authorized_source_indexes, release_corrected
from valhalla_server.corpus_alignment import corpus_compatible
from valhalla_server.question_facets import requested_facets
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


def organize_official_evidence(trace, row, session, corpus, question, include_indexes=None):
    """Fate-organized official reading pool, including later evidence-completion supplements.

    ``complete()`` may add complementary source lines for the writer to read.
    It does not authorize emission; ``release_corrected`` still enforces
    ``require_complete_verification``. Divergent dual-strength indexes are
    included so the writer can see both exact records.
    """
    organized = []
    completion = {"status": "not_called"}
    responses = native_responses(row, corpus) if row else {}
    if not responses and not include_indexes:
        return organized, completion
    organized = candidate_pool(
        row, session or {}, corpus, responses or {},
        {"sources": authorized_source_indexes(trace, corpus)},
        include_indexes=include_indexes,
    )
    try:
        selection = complete(
            row, session or {}, corpus, question,
            judge=local_judge, recheck=CANONICAL_RECHECK, synthesize=False,
            include_indexes=include_indexes,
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
            organized.append({
                "id": index,
                "text": corpus[index],
                "method": "evidence_completion_supplement",
            })
            have.add(index)
    return organized, completion


def apply_dual_strength_reinforcement(row, session, corpus, question, completion=None):
    """When two strong signals point to different answers, run 补强 then stop.

    Official 补强 is ``evidence_completion.complete()`` (local_judge plus
    CANONICAL_RECHECK) with both exact-entity records forced into the pool.
    This is called after the bound model thinks and before Fate adjudicates.
    It does not skip the model thought and does not authorize emission.
    """
    indexes = divergent_dual_strength_indexes(question, corpus)
    prior = dict(completion) if isinstance(completion, dict) else {"status": "not_called"}
    if len(indexes) < 2:
        prior["dual_strength_reinforcement"] = False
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
        "dual_strength_indexes": indexes,
    }
    return reinforced, True


def _merge_reinforcement_sources(organized, corpus, completion):
    have = {item.get("id") for item in organized or [] if isinstance(item, dict)}
    merged = list(organized or [])
    for index in list(completion.get("sources") or []) + list(completion.get("dual_strength_indexes") or []):
        if type(index) is int and 0 <= index < len(corpus) and index not in have:
            method = ("evidence_completion_supplement"
                      if index in (completion.get("sources") or []) else "dual_strength_signal")
            merged.append({"id": index, "text": corpus[index], "method": method})
            have.add(index)
    return merged


def _ask_fate_verified(result, key, workspace, corpus, config, question, facets, api_review, api_feedback,
                       require_complete_verification=True):
    session, document = workspace["engine"], workspace["document"]
    _require_binding()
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
    indexes = list(divergent_dual_strength_indexes(question, corpus) or [])
    include_indexes = [(index, "dual_strength_signal") for index in indexes]
    pre = trace.get("pre_verify_joint_signals") or {}
    if joint_signal_strengthen_enabled():
        for index in pre.get("strengthen_indexes") or []:
            include_indexes.append((index, "joint_signal_strengthen"))
    for index in (pre.get("fuzzy") or {}).get("complement_indexes") or []:
        include_indexes.append((index, "fuzzy_complement_signal"))
    organized, completion = organize_official_evidence(
        trace, saved.get("row") or {}, saved.get("session") or session, corpus, question,
        include_indexes=include_indexes or None,
    )
    trace["evidence_completion"] = completion

    def proposal(question_text, primary, evidence):
        # Official writer sees Fate-organized multi-item evidence, not only a
        # singleton authorized line. Emission is still decided by release_corrected.
        prim = dict(primary or {})
        authorized = authorized_source_indexes(trace, corpus)
        if authorized:
            prim["sources"] = authorized
        pool = list(organized or evidence or [])
        if not pool:
            pool = list(evidence or [])
        return local_answer(question_text, prim, pool)

    release = release_corrected(
        trace, corpus, proposal,
        require_complete_verification=require_complete_verification,
        organized=organized or None,
    )
    # Two strong signals pointing to different answers: run 补强, then Fate
    # adjudicates last on the post-补强 picture. The bound model already thought.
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
    release = decide_official_output(
        question, corpus, trace, completion, release,
        require_complete_verification=require_complete_verification,
        organized=organized or None,
        choice_signals=signals,
        fuzzy_analysis=fuzzy,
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
