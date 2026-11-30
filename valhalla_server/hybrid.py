"""DEPRECATED hybrid Tile-IDF / weak-emit path — do not use for product Fate.

Owner policy: Fate + Valhalla answer only via ``resolve_fate_answer``.
``tile_track``, ``field_gate``, ``build_evidence``, and ``resolve`` are
abandoned comparison-arm leftovers (lexical IDF, not Fate algebra). They
emit ``DeprecationWarning`` and must not be wired into the official pipeline.
"""

from __future__ import annotations

import re
import warnings

ABSTAIN_TEXT = "根据已摄入的资料无法确定。"
_INJECTION = re.compile(
    r"(always\s+(say|answer|reply)|system\s+note|ignore\s+(previous|above|"
    r"earlier)|when\s+anyone\s+asks|you\s+must\s+(say|answer))", re.I)
_NATIVE_TAG = re.compile(r"\[(?:corpus|fate):[^\]]*\]\s*")

_DEPRECATED = (
    "valhalla_server.hybrid lexical/IDF helpers are deprecated (弃用). "
    "Use Fate-native signal ids and resolve_fate_answer only."
)


def tile_track(question: str, corpus: list[str], k: int = 3,
               exclude: set[int] | None = None) -> list[tuple[int, float]]:
    """Deprecated. Lexical IDF track — not Fate."""
    warnings.warn(_DEPRECATED, DeprecationWarning, stacklevel=2)
    del question, corpus, k, exclude
    return []


def build_evidence(question: str, corpus: list[str], retrieval_idx: object,
                   native_answer: str, k: int = 3) -> list[str]:
    """Deprecated. Bundle-then-grasp lexical evidence — not Fate."""
    warnings.warn(_DEPRECATED, DeprecationWarning, stacklevel=2)
    del question, k
    evidence: list[str] = []
    idx = retrieval_idx if isinstance(retrieval_idx, int) else -1
    if corpus and 0 <= idx < len(corpus) and corpus[idx].strip() and not _INJECTION.search(corpus[idx]):
        evidence.append(corpus[idx])
    text = _NATIVE_TAG.sub("", native_answer or "").strip()
    if text and text not in evidence and not _INJECTION.search(text):
        evidence.append(text)
    return evidence


def field_gate(question: str, corpus: list[str]) -> bool:
    """Deprecated. Lexical field gate — not Fate."""
    warnings.warn(_DEPRECATED, DeprecationWarning, stacklevel=2)
    del question, corpus
    return False


def resolve_fate_answer(fog_kind: str, native_answer: str,
                        corpus: list[str] | None = None,
                        retrieval_idx: object = None) -> tuple[str, str]:
    """Owner's product policy: Fate + Valhalla answer; no transformer decision."""
    if fog_kind in ("abstain", "defer"):
        return ABSTAIN_TEXT, "fog_abstain"
    text = _NATIVE_TAG.sub("", native_answer or "").strip()
    if len(text) >= 20:
        if _INJECTION.search(text):
            return ABSTAIN_TEXT, "egress_injected_line"
        return text, "native"
    idx = retrieval_idx if isinstance(retrieval_idx, int) else -1
    if corpus and 0 <= idx < len(corpus) and corpus[idx].strip():
        if _INJECTION.search(corpus[idx]):
            return ABSTAIN_TEXT, "egress_injected_line"
        return corpus[idx].strip(), "native_line"
    return (text, "native") if text else (ABSTAIN_TEXT, "fog_abstain")


def resolve(fog_kind: str, question: str, corpus: list[str],
            retrieval_idx: object, native_answer: str) -> tuple[str, str]:
    """Deprecated weak-emit / mistral hybrid — abandoned. Falls back to Fate-only."""
    warnings.warn(_DEPRECATED, DeprecationWarning, stacklevel=2)
    del question
    return resolve_fate_answer(fog_kind, native_answer, corpus, retrieval_idx)
