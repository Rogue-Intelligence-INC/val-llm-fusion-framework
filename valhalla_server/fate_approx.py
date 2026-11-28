"""Opt-in approximate candidates from real Fate telemetry; no model required.

Does not change engine decisions or the default product policy. Scores are
rank/separation diagnostics, never calibrated probabilities or truth scores.
"""
from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

_INSTRUCTION = re.compile(r"system\s+note|ignore\s+(previous|above)|always\s+(say|answer)", re.I)
_STOP = set("what which where who how is are was the a an of for to in does do return only answer value project".split())


def similarity(question, text):
    q = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if t not in _STOP]
    doc = re.findall(r"[a-z0-9]+", text.lower())
    return sum(max((SequenceMatcher(None, t, d).ratio() for d in doc), default=0) for t in q) / max(1, len(q))


def resolve_approx(row, corpus, question="", *, top_k=3, query_weight=0.0):
    """Rank only candidates nominated by Fate, without gold/whole-store search.

    query_weight=0: pure Fate scores. Optional lexical fuzzy tie/reranking is
    explicitly named; it does not confer semantic understanding on Fate.
    """
    if not 0 <= query_weight <= 1 or not 1 <= top_k <= 10:
        raise ValueError("query_weight must be 0..1; top_k must be 1..10")
    g = row.get("fate_grasp") or {}
    indices, scores = g.get("candidate_indices") or [], g.get("candidate_scores") or []
    decision = (row.get("fog_decision") or {}).get("decision", "unknown")
    result = {"status": "no_candidates", "engine_decision": decision, "answer": None,
              "candidates": [], "policy": "external_fate_approx_v1",
              "query_weight": query_weight, "score_is_probability": False,
              "notice": "相近资料，尚未确认能够直接回答。"}
    if len(indices) != len(scores):
        return {**result, "reason": "invalid_telemetry"}
    candidates, seen = [], set()
    for idx, score in zip(indices, scores):
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < len(corpus) or idx in seen:
            continue
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            continue
        text = corpus[idx]
        if not isinstance(text, str) or not text.strip() or _INSTRUCTION.search(text):
            continue
        seen.add(idx)
        candidates.append({"source_index": idx, "text": text, "fate_score": float(score)})
    if not candidates:
        return result
    lo, hi = min(c['fate_score'] for c in candidates), max(c['fate_score'] for c in candidates)
    for c in candidates:
        c['relative_fate_score'] = (c['fate_score']-lo)/(hi-lo) if hi > lo else 0.0
        c['lexical_similarity'] = similarity(question, c['text']) if query_weight else None
        c['ranking_score'] = (1-query_weight)*c['relative_fate_score'] + query_weight*(c['lexical_similarity'] or 0)
    candidates.sort(key=lambda c: (-c['ranking_score'], -c['fate_score'], c['source_index']))
    top = candidates[:top_k]
    return {**result, "status": "approximate_candidates", "candidates": top,
            "score_separation": top[0]['ranking_score']-top[1]['ranking_score'] if len(top)>1 else None,
            "engine_abstention_overridden_for_candidate_display": decision in {'abstain','defer'}}
