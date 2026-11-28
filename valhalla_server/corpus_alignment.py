"""Align original evidence lines with the corpus the current (older) engine returns.

The Nov 15 valhalla_base binary writes session.corpus after strip_all_citations
(fate_adaptive_algebra.rs). That function collapses whitespace and drops tokens
that look like Fate citation tags, including a false positive: any token that
starts with "D" and contains ":" (for example "Deception:"). This module does
not change that engine. It:

- keeps the caller\'s original lines as the citation and model-facing text
- accepts a returned corpus only when every line is identical to the original
  or is exactly the known engine scrub of that original, in the same order
- still raises a preservation failure when the returned corpus is unexplained,
  reordered, truncated, or otherwise damaged

The engine-side Fate scorer still will not see false-positive-stripped tokens
such as "Deception:". That limitation is recorded in the alignment report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Engine tag tokens (starts with fate: / corpus:). Real address-style citations
# look like D2:8 or D12:3:4 — not ordinary words such as "Deception:".
_ENGINE_TAG_PREFIX = ("fate:", "corpus:")
_REAL_D_CITATION = re.compile(r"^D\d+(?::\d+)+$")
_CORPUS_PREFIX = "[corpus:"


def engine_strip_all_citations(answer: str) -> str:
    """Exact Python port of the engine strip_all_citations used by the Nov 15 binary."""
    s = answer
    if s.startswith(_CORPUS_PREFIX):
        idx = s.find("]")
        if idx != -1:
            s = s[idx + 1 :].strip()

    def keep(token: str) -> bool:
        bare = token.strip("[],.")
        if bare.startswith("fate:") or bare.startswith("corpus:"):
            return False
        if bare.startswith("D") and ":" in bare:
            return False
        return True

    return " ".join(t for t in s.split() if keep(t))


def is_real_citation_token(token: str) -> bool:
    bare = token.strip("[],.")
    if any(bare.startswith(p) for p in _ENGINE_TAG_PREFIX):
        return True
    if bare.startswith("[corpus:"):
        return True
    return bool(_REAL_D_CITATION.fullmatch(bare))


def is_false_positive_d_token(token: str) -> bool:
    bare = token.strip("[],.")
    return bare.startswith("D") and ":" in bare and not is_real_citation_token(token)


def _token_changes(original: str, scrubbed: str) -> list[dict]:
    changes: list[dict] = []
    if " ".join(original.split()) != original and engine_strip_all_citations(original) == scrubbed:
        if original != scrubbed:
            changes.append({"type": "whitespace_normalized"})
    orig_tokens = original.split()
    kept = {t.strip("[],.") for t in scrubbed.split()}
    for token in orig_tokens:
        bare = token.strip("[],.")
        expected_kept = engine_strip_all_citations(token)
        if expected_kept == "" or bare not in kept and token not in scrubbed.split():
            if is_real_citation_token(token):
                changes.append({"type": "real_citation_stripped", "token": token})
            elif is_false_positive_d_token(token):
                changes.append({"type": "false_positive_d_token_stripped", "token": token})
            elif not expected_kept:
                # token disappeared solely due to the known filter
                changes.append({"type": "engine_token_stripped", "token": token})
    return changes


@dataclass
class LineMap:
    index: int
    original: str
    engine: str
    changes: list[dict] = field(default_factory=list)


@dataclass
class Alignment:
    ok: bool
    reason: str
    lines: list[LineMap] = field(default_factory=list)
    engine_limitation: str | None = None

    def originals(self) -> list[str]:
        return [row.original for row in self.lines]

    def engine_lines(self) -> list[str]:
        return [row.engine for row in self.lines]

    def report(self) -> dict:
        payload = {
            "status": "aligned" if self.ok else "rejected",
            "reason": self.reason,
            "n_lines": len(self.lines),
            "changed_lines": [row.index for row in self.lines if row.original != row.engine],
            "changes": [
                {"index": row.index, "changes": row.changes}
                for row in self.lines if row.changes
            ],
        }
        if self.engine_limitation:
            payload["engine_limitation"] = self.engine_limitation
        return payload


def align_corpus(original_lines, returned_lines) -> Alignment:
    """Map returned engine corpus to the original lines, or reject the corpus."""
    if not isinstance(original_lines, list) or not isinstance(returned_lines, list):
        return Alignment(False, "corpus_not_a_list")
    if any(not isinstance(x, str) for x in original_lines + returned_lines):
        return Alignment(False, "corpus_line_not_text")
    if len(returned_lines) != len(original_lines):
        return Alignment(False, "line_count_mismatch")
    mapped: list[LineMap] = []
    limitation = None
    for index, (original, returned) in enumerate(zip(original_lines, returned_lines)):
        expected = engine_strip_all_citations(original)
        if returned == original:
            mapped.append(LineMap(index, original, returned, []))
            continue
        if returned != expected:
            return Alignment(False, "unexplained_line_mutation")
        changes = _token_changes(original, returned)
        if any(c["type"] == "false_positive_d_token_stripped" for c in changes):
            limitation = (
                "The current engine strips tokens that start with 'D' and contain ':'; "
                "original wording is kept for citations and model-facing evidence, "
                "but native Fate scoring inside the engine does not see those tokens."
            )
        mapped.append(LineMap(index, original, returned, changes))
    reason = "identical" if all(row.original == row.engine for row in mapped) else "known_engine_scrub"
    return Alignment(True, reason, mapped, limitation)


def corpus_compatible(returned_lines, original_lines) -> Alignment:
    """True-compatible when returned is verbatim or a known 1:1 engine scrub of original."""
    if returned_lines == original_lines:
        if not isinstance(original_lines, list):
            return Alignment(False, "corpus_not_a_list")
        lines = [LineMap(i, line, line, []) for i, line in enumerate(original_lines)]
        return Alignment(True, "identical", lines)
    return align_corpus(original_lines, returned_lines)
