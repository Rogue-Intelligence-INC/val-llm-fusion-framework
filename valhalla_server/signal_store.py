"""Pure signal index and gravity-based page-in for long Fate sequences.

The corpus remains the authority. This module only indexes immutable signal
units and nominates which unit ids should be loaded into the next bound-model
batch. It never assigns a label, a winner, or an answer: the caller still feeds
loaded units through the ordinary Fate assignment and field computation.

The nominator combines four deliberately complementary channels:

* field_retrieval rankings over a provisional (mostly zero-score) field;
* option-exclusive anchors and contrast cues for choice sequences;
* exact-identifier and structure-group connections;
* adjacency to already loaded high-energy signals, plus a complementary-side
  search so a single negation window cannot monopolize the active page.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from typing import Any

from valhalla_server import field_retrieval

VERSION = 1


def corpus_fingerprint(corpus) -> str:
    """Stable id for the exact read sequence a sidecar was built from."""
    return hashlib.sha256(
        json.dumps(list(corpus or []), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def query_fingerprint(question: str, corpus) -> str:
    return hashlib.sha256(
        json.dumps([question or "", corpus_fingerprint(corpus)], ensure_ascii=False).encode("utf-8")
    ).hexdigest()


class SignalStore:
    """In-memory index over Fate signal units; serializable as a session sidecar."""

    def __init__(self, units, *, corpus_sha256: str = "", window_kind: str = ""):
        self.units: list[dict[str, Any]] = []
        self.by_id: dict[int, dict[str, Any]] = {}
        self.by_line: dict[int, list[int]] = defaultdict(list)
        self.tokens: dict[int, set[str]] = {}
        self.postings: dict[str, set[int]] = defaultdict(set)
        self.corpus_sha256 = corpus_sha256
        self.window_kind = window_kind
        for raw in units or []:
            if not isinstance(raw, dict) or not str(raw.get("id", "")).isdigit():
                continue
            unit = dict(raw)
            uid = int(unit["id"])
            unit["id"] = uid
            unit["seq_index"] = int(unit.get("seq_index") or uid)
            index = unit.get("line_index")
            index = int(index) if type(index) is int else 0
            unit["line_index"] = index
            self.units.append(unit)
            self.by_id[uid] = unit
            self.by_line[index].append(uid)
            terms = field_retrieval._tokens(unit.get("text") or "")
            self.tokens[uid] = terms
            for term in terms:
                self.postings[term].add(uid)

    @classmethod
    def build(cls, question: str, corpus, units, *, window_kind: str = "") -> "SignalStore":
        return cls(units, corpus_sha256=corpus_fingerprint(corpus), window_kind=window_kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "corpus_sha256": self.corpus_sha256,
            "window_kind": self.window_kind,
            "units": self.units,
        }

    @classmethod
    def from_dict(cls, raw: Any, corpus) -> "SignalStore | None":
        if not isinstance(raw, dict) or raw.get("version") != VERSION:
            return None
        if raw.get("corpus_sha256") != corpus_fingerprint(corpus):
            return None
        return cls(raw.get("units") or [], corpus_sha256=str(raw.get("corpus_sha256") or ""),
                   window_kind=str(raw.get("window_kind") or ""))

    def provisional_field(self, scores: dict[int, float] | None = None,
                          *, only: set[int] | None = None) -> dict[str, Any]:
        """A score-shaped field for the pure retriever; no constraint is applied."""
        assigned = scores or {}
        signals = []
        for unit in self.units:
            uid = int(unit["id"])
            if only is not None and uid not in only:
                continue
            signals.append({
                "id": uid,
                "signal_id": unit.get("signal_id"),
                "line_index": unit.get("line_index"),
                "score": max(0.0, float(assigned.get(uid) or 0.0)) / 10.0,
                "text": unit.get("text") or "",
            })
        return {"kind": "fate_signal_page_index", "signals": signals}

    def _idf(self) -> dict[str, float]:
        n = max(1, len(self.units))
        return {
            term: math.log(1.0 + n / (1.0 + len(ids)))
            for term, ids in self.postings.items()
        }

    def _lexical_ranking(self, question: str) -> list[int]:
        terms = field_retrieval._expanded_terms(question)
        idf = self._idf()
        scores: dict[int, float] = {}
        for uid, row_tokens in self.tokens.items():
            scores[uid] = sum(idf.get(term, 1.0) * weight
                              for term, weight in terms.items()
                              if term in row_tokens)
        return _ordered(scores)

    def _retrieval_rankings(self, question: str, scores: dict[int, float],
                            pairs: list[tuple[str, str]]) -> list[tuple[list[int], float]]:
        field = self.provisional_field(scores)
        rankings: list[tuple[list[int], float]] = []
        answer_rows = field_retrieval.retrieve_answer_signals(
            question, field, limit=max(1, len(self.units))
        )
        rankings.append(([int(row["id"]) for row in answer_rows if str(row.get("id", "")).isdigit()], 1.0))
        if pairs:
            choice_rows = field_retrieval.retrieve_choice_units(
                question, field, pairs, limit=max(1, len(self.units))
            )
            rankings.append(([int(row["id"]) for row in choice_rows if str(row.get("id", "")).isdigit()], 1.2))
        return rankings

    def _adjacency_ranking(self, scores: dict[int, float], loaded: set[int]) -> list[int]:
        if not loaded:
            return []
        anchors = sorted(
            (uid for uid in loaded if float(scores.get(uid) or 0.0) > 0),
            key=lambda uid: (-float(scores.get(uid) or 0.0), uid),
        )[:3]
        if not anchors:
            return []
        positions = {uid: int(self.by_id[uid].get("seq_index") or uid) for uid in self.by_id}
        out: dict[int, float] = {}
        for uid in self.by_id:
            out[uid] = max(1.0 / (1.0 + abs(positions[uid] - positions[anchor]))
                           for anchor in anchors)
        return _ordered(out)

    def _complement_ranking(self, pairs: list[tuple[str, str]],
                            scores: dict[int, float], loaded: set[int]) -> list[int]:
        if not pairs or not loaded:
            return []
        anchors = field_retrieval.option_anchor_terms(pairs)
        owner: dict[str, str] = {}
        for label, terms in anchors.items():
            for term in terms:
                owner.setdefault(term, label)
        opened: list[tuple[str, set[str]]] = []
        for uid in loaded:
            if float(scores.get(uid) or 0.0) <= 0:
                continue
            weight, marker = field_retrieval.contrast_cue(self.by_id[uid].get("text") or "")
            if not weight or not marker:
                continue
            matched = {term for term in (self.tokens.get(uid) or set()) if term in owner}
            if matched:
                opened.append((marker, matched))
        if not opened:
            return []
        out: dict[int, float] = {}
        for uid in self.by_id:
            weight, marker = field_retrieval.contrast_cue(self.by_id[uid].get("text") or "")
            if not weight or not marker:
                continue
            matched = {term for term in (self.tokens.get(uid) or set()) if term in owner}
            if not matched:
                continue
            for open_marker, open_anchors in opened:
                if marker == open_marker:
                    continue
                union = matched | open_anchors
                overlap = len(matched & open_anchors) / max(len(union), 1)
                if overlap < 0.75:
                    out[uid] = max(out.get(uid, 0.0), weight * (1.0 - overlap))
        return _ordered(out)

    def nominate(self, question: str, *, pairs: list[tuple[str, str]] | None = None,
                 scores: dict[int, float] | None = None, loaded: set[int] | None = None,
                 limit: int = 12, exact_indexes=(), group_indexes=()) -> list[int]:
        """Rank unloaded units by field gravity. No candidate becomes an answer."""
        assigned = scores or {}
        seen = set(loaded or ())
        candidates = [uid for uid in self.by_id if uid not in seen]
        if not candidates or limit <= 0:
            return []
        candidate_set = set(candidates)
        exact_lines = {int(i) for i in exact_indexes if type(i) is int}
        group_lines = {int(i) for i in group_indexes if type(i) is int}
        fused: dict[int, float] = defaultdict(float)
        rankings = self._retrieval_rankings(question, assigned, list(pairs or []))
        rankings.append((self._lexical_ranking(question), 0.6))
        rankings.append((self._adjacency_ranking(assigned, seen), 0.5))
        rankings.append((self._complement_ranking(list(pairs or []), assigned, seen), 0.9))
        for ordering, weight in rankings:
            for position, uid in enumerate(ordering):
                if uid in candidate_set:
                    fused[uid] += weight / (60.0 + position)
        for order, index in enumerate(sorted(exact_lines)):
            for uid in self.by_line.get(index, []):
                if uid in candidate_set:
                    fused[uid] += 1.0 / (60.0 + order)
        for order, index in enumerate(sorted(group_lines)):
            for uid in self.by_line.get(index, []):
                if uid in candidate_set:
                    fused[uid] += 0.35 / (60.0 + order)
        exact = {
            uid for uid in candidates
            if int(self.by_id[uid].get("line_index") or -1) in exact_lines
        }
        ordered = sorted(
            candidates,
            key=lambda uid: (
                uid in exact,
                fused.get(uid, 0.0),
                float(assigned.get(uid) or 0.0),
                -uid,
            ),
            reverse=True,
        )
        return ordered[:limit]


def _ordered(scores: dict[int, float]) -> list[int]:
    return [uid for uid, _score in sorted(
        scores.items(), key=lambda item: (-item[1], item[0])
    ) if _score > 0.0] or [uid for uid in sorted(scores)]
