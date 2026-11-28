"""Unlimited multi-strength comparison and Fate integration for official emission.

Product rule: any number of strong signals may be compared (多强比), not only a
pair. Dual-strength ``forward_signal_tie`` is not an emission gate. Fate
integrates after 补齐 and may release a determinate result.
"""
from __future__ import annotations

from math import isfinite
from typing import Any

JOINT_STRONG_FLOOR = 0.65


def _as_int_list(values) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for item in values or []:
        if type(item) is int and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _thought_text(release: dict[str, Any] | None) -> str:
    release = release or {}
    thought = (release.get("model_thought") or "").strip()
    if thought:
        return thought
    for step in release.get("steps") or []:
        if isinstance(step, dict) and step.get("action") == "model_thought":
            text = (step.get("answer") or "").strip()
            if text:
                return text
    return ""


def _abstain_template(text: str) -> bool:
    value = (text or "").strip()
    return value in {"根据已摄入的资料无法确定。", "Unable to determine from the ingested evidence."}


def multi_strength_indexes(question, corpus, *, line_signals=None, responses=None) -> list[int]:
    """Every strong source index, with no pair cap.

    Strong means any of: an exact-identifier line, a positive native Fate
    score, or a joint/boost line signal at or above JOINT_STRONG_FLOOR.
    """
    from valhalla_server.fate_coverage import exact_identifier_distinct_indexes

    corpus = list(corpus or [])
    found: list[int] = []
    seen: set[int] = set()

    def add(index):
        if type(index) is int and 0 <= index < len(corpus) and index not in seen:
            found.append(index)
            seen.add(index)

    for index in exact_identifier_distinct_indexes(question, corpus):
        add(index)

    native: dict[int, float] = {}
    if isinstance(responses, dict):
        for key, value in responses.items():
            if type(key) is int:
                try:
                    native[key] = float(value)
                except (TypeError, ValueError):
                    continue
    for index, score in native.items():
        if isfinite(score) and score > 0:
            add(index)

    for row in line_signals or []:
        if not isinstance(row, dict):
            continue
        index = row.get("index")
        joint = row.get("joint")
        boost = row.get("boost")
        try:
            mass = float(joint if joint is not None else (boost if boost is not None else 0.0))
        except (TypeError, ValueError):
            mass = 0.0
        native_score = row.get("native_score")
        try:
            native_mass = float(native_score) if native_score is not None else 0.0
        except (TypeError, ValueError):
            native_mass = 0.0
        if (isfinite(mass) and mass >= JOINT_STRONG_FLOOR) or (isfinite(native_mass) and native_mass > 0):
            add(index)

    return found


def compare_multi_strength(question, corpus, *, line_signals=None, responses=None,
                           choice_signals=None) -> dict[str, Any]:
    """Compare any number of strong signals. Does not authorize or withhold.

    When the corpus carries an ID/long-doc sequence, attaches an integrated
    energy field and adjudicates a winner by field mass (反污染: a short
    high-native leak does not beat a much heavier structural node).
    """
    from valhalla_server.bound_fate import explicit_supersession_among
    from valhalla_server.choice_signals import (
        selection_energy_field,
        selection_option_bodies_ready,
    )
    from valhalla_server.fate_coverage import exact_identifier_distinct_indexes
    from valhalla_server.sequence_signals import (
        detect_sequence_structure,
        integrated_energy_field,
        materialize_signals_with_physics,
    )

    corpus = list(corpus or [])
    signals = line_signals
    if signals is None and isinstance(choice_signals, dict):
        signals = choice_signals.get("line_signals")
    # Long-question 泛选择 with option bodies: option groups alone.
    option_only = bool(
        isinstance(choice_signals, dict)
        and (
            choice_signals.get("option_only")
            or selection_option_bodies_ready(choice_signals.get("options") or {})
        )
    )
    indexes = multi_strength_indexes(
        question, corpus,
        line_signals=None if option_only else signals,
        responses=None if option_only else responses,
    )
    structure = detect_sequence_structure(question, corpus)
    # Structure cut → immediate Fate signal ids + passive physics on every line/group.
    pipeline_physics = materialize_signals_with_physics(corpus, responses, structure)
    energy_field = None
    field_adjudication = None
    # 泛选择: identified options → compare option-group strengths only.
    choice_options = None
    if option_only:
        choice_options = (choice_signals or {}).get("options") or {}
    if choice_options is not None:
        energy_field = (
            choice_signals.get("selection_field")
            if isinstance(choice_signals.get("selection_field"), dict)
            else None
        )
        if not energy_field:
            from valhalla_server.choice_signals import fate_option_native_scores

            fate_scores = choice_signals.get("option_fate_scores")
            if not isinstance(fate_scores, dict):
                fate_scores = fate_option_native_scores(
                    question, choice_options, corpus,
                )
            energy_field = selection_energy_field(
                choice_options, corpus, fate_scores=fate_scores, line_responses=responses,
            )
        # Selection field is the adjudication contract when options are identified.
        # Never replace it with a module-winner side path.
        selection_winners = list(energy_field.get("winner_indexes") or [])
        for index in energy_field.get("ranked_indexes") or []:
            if type(index) is int and index not in indexes and 0 <= index < len(corpus):
                indexes.append(index)
        winner = energy_field.get("leader_index")
        winner_indexes = list(
            energy_field.get("winner_indexes")
            or selection_winners
            or ([winner] if type(winner) is int else [])
        )
        field_adjudication = {
            "kind": "selection_option_field",
            "option_only": True,
            "winner": winner,
            "winner_label": energy_field.get("winner_label"),
            "winner_group_id": energy_field.get("winner_group_id"),
            "winner_signal_id": energy_field.get("winner_signal_id") or energy_field.get("winner_group_id"),
            "winner_indexes": winner_indexes,
            "ranked_indexes": list(energy_field.get("ranked_indexes") or []),
            "energy": energy_field.get("energy"),
            "n_groups": energy_field.get("n_groups"),
            "similar_groups": bool(energy_field.get("similar_groups")),
            "similar_group_ids": list(energy_field.get("similar_group_ids") or []),
            "native_leader": None,
            "corpus_signal_winner": bool(energy_field.get("corpus_signal_winner")),
            "adjudication_mode": energy_field.get("adjudication_mode"),
            "set_folded": bool(energy_field.get("set_folded")),
            # Folded set is one path signal — no 反污染 exclude of set members.
            # Thesis unique winner may 反污染 losing theses.
            "anti_contamination": bool(
                winner_indexes
                and not energy_field.get("set_folded")
                and (energy_field.get("n_groups") or 0) >= 2
                and energy_field.get("adjudication_mode") == "weak_link_thesis"
            ),
        }
    elif structure.get("is_sequence"):
        energy_field = integrated_energy_field(structure, corpus, responses)
        for index in energy_field.get("ranked_indexes") or []:
            if type(index) is int and index not in indexes and 0 <= index < len(corpus):
                indexes.append(index)
        mass_by_index = {
            row["index"]: row["mass"]
            for row in (energy_field.get("nodes") or [])
            if isinstance(row, dict) and type(row.get("index")) is int
        }
        winner = energy_field.get("leader_index")
        winner_indexes = list(energy_field.get("winner_indexes") or ([winner] if type(winner) is int else []))
        native_leader = None
        if isinstance(responses, dict) and responses:
            try:
                native_leader = max(
                    (index for index in (energy_field.get("ranked_indexes") or []) if index in responses),
                    key=lambda index: float(responses.get(index) or 0.0),
                    default=None,
                )
            except (TypeError, ValueError):
                native_leader = None
        field_adjudication = {
            "kind": "integrated_energy_field",
            "winner": winner,
            "winner_group_id": energy_field.get("winner_group_id"),
            "winner_signal_id": energy_field.get("winner_signal_id") or energy_field.get("winner_group_id"),
            "winner_indexes": winner_indexes,
            "ranked_indexes": list(energy_field.get("ranked_indexes") or []),
            "energy": energy_field.get("energy"),
            "n_groups": energy_field.get("n_groups"),
            "similar_groups": bool(energy_field.get("similar_groups")),
            "similar_group_ids": list(energy_field.get("similar_group_ids") or []),
            "native_leader": native_leader,
            "anti_contamination": bool(
                winner_indexes
                and type(native_leader) is int
                and native_leader not in set(winner_indexes)
                and mass_by_index.get(winner or -1, 0.0) > mass_by_index.get(native_leader, 0.0)
            ),
        }
    mass_by_index = {
        row["index"]: row["mass"]
        for row in ((energy_field or {}).get("nodes") or [])
        if isinstance(row, dict) and type(row.get("index")) is int
    }
    line_physics = {
        row["index"]: row
        for row in (pipeline_physics.get("lines") or [])
        if isinstance(row, dict) and type(row.get("index")) is int
    }
    rows = []
    for index in indexes:
        text = corpus[index] if 0 <= index < len(corpus) else ""
        score = None
        if isinstance(responses, dict) and index in responses:
            try:
                score = float(responses[index])
            except (TypeError, ValueError):
                score = None
        physics = line_physics.get(index) or {}
        if score is None and physics.get("strength") is not None:
            try:
                score = float(physics.get("strength") or 0.0)
            except (TypeError, ValueError):
                score = None
        joint = boost = llm = None
        for row in signals or []:
            if isinstance(row, dict) and row.get("index") == index:
                joint, boost, llm = row.get("joint"), row.get("boost"), row.get("llm")
                if score is None:
                    try:
                        score = float(row.get("native_score")) if row.get("native_score") is not None else None
                    except (TypeError, ValueError):
                        score = None
                break
        rows.append({
            "index": index,
            "signal_id": physics.get("signal_id"),
            "text_preview": (text or "")[:160],
            "native_score": score,
            "field_mass": mass_by_index.get(index),
            "joint": joint,
            "boost": boost,
            "llm": llm,
        })
    texts = [(corpus[index] or "").strip().casefold() for index in indexes if 0 <= index < len(corpus)]
    distinct_texts = list(dict.fromkeys(texts))
    exact = exact_identifier_distinct_indexes(question, corpus)
    supersession = False
    if len(exact) >= 2:
        try:
            supersession = bool(explicit_supersession_among(corpus, exact))
        except (OSError, RuntimeError, ValueError, TypeError):
            supersession = False
    return {
        "kind": "multi_strength_comparison",
        "n_strong": len(indexes),
        "indexes": indexes,
        "rows": rows,
        "agree": len(distinct_texts) <= 1,
        "disagreement": len(distinct_texts) > 1,
        "distinct_texts": len(distinct_texts),
        "exact_identifier_indexes": list(exact),
        "supersession": supersession,
        "pair_capped": False,
        "energy_field": energy_field,
        "field_adjudication": field_adjudication,
        "pipeline_physics": pipeline_physics,
    }


def integrate_official_answer(question, corpus, verification, completion, release, *,
                              choice_signals=None, fuzzy_analysis=None,
                              multi_strength=None, require_complete_verification=True,
                              front_check=None) -> dict[str, Any]:
    """Fate integrates check/correct/supplement channels and alone decides emit.

    Front stages (verify, organize, thought, 补齐) prepare material.
    ``require_complete_verification`` is weighed with supplements — not a second
    emitter. boost/fuzzy are output reference routes; option field is the
    selection path; bound LLM probe judgment is strong reference once done.
    """
    from valhalla_server.hybrid import ABSTAIN_TEXT
    from valhalla_server.fuzzy_signals import _compatible_label
    from valhalla_server.choice_signals import (
        answer_text_for_option_label,
        leading_option_from_text,
        llm_judgment_strong_reference,
    )

    thought = _thought_text(release)
    release = release or {}
    released = (release.get("answer") or "").strip()
    if _abstain_template(released) or released == (ABSTAIN_TEXT or "").strip():
        released = ""
    completion = completion if isinstance(completion, dict) else {}
    suggested = (completion.get("answer") or completion.get("suggested_answer") or "").strip()
    if _abstain_template(suggested):
        suggested = ""
    # front_check / require_complete_verification: recorded by decide_official_output;
    # incomplete verify does not clear a determinate candidate (Fate sole emitter).
    del verification, require_complete_verification, front_check
    winner_pre = release.get("winner_fate_answer") if isinstance(release.get("winner_fate_answer"), dict) else {}

    if multi_strength is None:
        multi_strength = compare_multi_strength(
            question, corpus,
            line_signals=(choice_signals or {}).get("line_signals") if isinstance(choice_signals, dict) else None,
            choice_signals=choice_signals,
        )

    winner_fate = winner_pre
    # Prefer an answer Fate already wrote under the winner signal id.
    if winner_fate.get("status") == "answered" and (release.get("answer") or "").strip():
        candidate = (release.get("answer") or "").strip()
    else:
        candidate = released or thought or suggested
    if _abstain_template(candidate):
        candidate = ""
    # Writer failed on a selected path: keep prior thought for Fate (path_only).
    # Only wipe when a non-path clear explicitly emptied the release answer.
    if (
        winner_fate.get("status") in {"empty", "abstained", "unavailable"}
        and not winner_fate.get("path_only")
        and not (release.get("answer") or "").strip()
    ):
        candidate = ""

    fuzzy = fuzzy_analysis if isinstance(fuzzy_analysis, dict) else {}
    # boost/fuzzy: output reference only — never invent selection strength.
    option_only = bool(isinstance(choice_signals, dict) and choice_signals.get("option_only"))
    joint_option = (fuzzy.get("joint_candidate") or {}).get("option")
    refined = None
    if candidate and joint_option and fuzzy.get("is_fuzzy") and not option_only:
        try:
            if _compatible_label(joint_option, candidate):
                refined = "fuzzy_reference_compatible"
        except (TypeError, ValueError):
            refined = None

    adjudication = (multi_strength or {}).get("field_adjudication") or {}
    energy_field = (multi_strength or {}).get("energy_field") or {}
    winner_indexes = _as_int_list(adjudication.get("winner_indexes") or energy_field.get("winner_indexes"))
    winner_signal_id = adjudication.get("winner_signal_id") or energy_field.get("winner_signal_id")
    winner_label = adjudication.get("winner_label") or energy_field.get("winner_label")
    field_sources = _as_int_list(adjudication.get("ranked_indexes") or energy_field.get("ranked_indexes"))
    similar_groups = bool(adjudication.get("similar_groups") or energy_field.get("similar_groups"))
    is_fuzzy = bool(fuzzy.get("is_fuzzy")) and not option_only
    selection_field = adjudication.get("kind") == "selection_option_field"
    from valhalla_server.sequence_signals import sources_on_winner_signal, sources_only_on_non_winner

    # Highly similar group signals: withhold pending evidence (covers group signals).
    if similar_groups and (winner_indexes or (selection_field and winner_label)) and not is_fuzzy:
        return {
            "decision": "abstain",
            "reason": "high_similarity_group_signals",
            "answer": "",
            "sources": [],
            "multi_strength": multi_strength,
            "fuzzy_refine": "similar_groups_withhold",
        }

    # 有胜者（含集合折成的一个信号）→ 放行；无胜者路径才据答.
    # LLM probe judgment done → 强参考（Writer 不得凭写池正文翻盘字母）.
    # Never invent / lock the official answer from structure winner_label alone.
    if selection_field and not similar_groups:
        if winner_fate.get("status") == "answered" and (release.get("answer") or "").strip():
            candidate = (release.get("answer") or "").strip()
            refined = refined or "selection_option_winner_path"
        elif (release.get("answer") or thought or "").strip():
            candidate = (release.get("answer") or thought or "").strip()
            refined = refined or "selection_path_writer_thought"
        # Strip a bare path letter that was never Writer content.
        if (
            winner_label
            and candidate
            and candidate.strip() == str(winner_label).strip()
            and winner_fate.get("path_hint_used")
        ):
            candidate = (thought or "").strip()
            refined = "selection_rejected_label_lock"
        signals = choice_signals if isinstance(choice_signals, dict) else {}
        options = signals.get("options") if isinstance(signals.get("options"), dict) else {}
        llm_ref = signals.get("llm_strong_reference") or llm_judgment_strong_reference(
            llm_probe=signals.get("llm_probe"),
            option_pack=signals.get("option_signals"),
            options=options,
        )
        if llm_ref:
            cand_label = leading_option_from_text(candidate or "", options) if options else None
            if not cand_label and candidate and candidate.strip() == str(llm_ref).strip():
                cand_label = str(llm_ref).strip()
            if cand_label != str(llm_ref).strip():
                candidate = answer_text_for_option_label(
                    llm_ref, options, fallback=(thought or candidate or llm_ref),
                )
                refined = "llm_judgment_strong_reference"

    # Membership by standard signal id / source indexes — not word matching.
    release_sources = _as_int_list(release.get("sources"))
    completion_sources = _as_int_list(completion.get("sources"))
    cited = release_sources or completion_sources
    rejected_non_winner = False
    field_contest = bool(adjudication.get("anti_contamination") or (adjudication.get("n_groups") or 0) >= 2)
    if candidate and winner_indexes and field_contest and not is_fuzzy:
        on_winner = (
            winner_fate.get("status") == "answered"
            or bool(winner_fate.get("path_only"))
            or sources_on_winner_signal(cited, energy_field)
            or sources_on_winner_signal(release_sources, energy_field)
        )
        if release.get("winner_signal_id") and release.get("winner_signal_id") == winner_signal_id:
            if winner_fate.get("status") == "answered" or winner_fate.get("path_only"):
                on_winner = True
        if not on_winner and sources_only_on_non_winner(cited or release_sources, energy_field):
            rejected_non_winner = True
            candidate = ""
            refined = "winner_priority_rejected_non_winner_signal"

    if (not candidate and suggested and sources_on_winner_signal(completion_sources, energy_field)
            and winner_fate.get("status") == "answered"):
        candidate = suggested
        refined = refined or "winner_priority_completion"

    if not candidate:
        return {
            "decision": "abstain",
            "reason": ("winner_priority_await_winner_answer" if rejected_non_winner and winner_indexes
                       else "fate_integrated_abstain"),
            "answer": "",
            "sources": winner_indexes if rejected_non_winner else [],
            "multi_strength": multi_strength,
            "fuzzy_refine": refined,
        }

    # Sources: winner signal first; other indexes only as supplements.
    sources = list(winner_indexes)
    for index in field_sources + release_sources + completion_sources:
        if index not in sources:
            sources.append(index)
    if not sources:
        sources = _as_int_list((multi_strength or {}).get("indexes"))
    if winner_indexes and not is_fuzzy:
        sources = list(winner_indexes) + [index for index in sources if index not in set(winner_indexes)]

    return {
        "decision": "answer",
        "reason": "fate_integrated_answer",
        "answer": candidate,
        "sources": sources,
        "multi_strength": multi_strength,
        "fuzzy_refine": refined,
        "winner_signal_id": winner_signal_id,
    }
