"""Split a multi-fact question into Fate facets without hardcoding item IDs.

Default Fate verify uses one facet (the full question) and typically authorizes
at most one source. Multi-fact questions then lose remaining required facts.
This splitter looks only at the question wording (and/both/along with/as well
as/together with/separately for, and "what ... and which ..." style stems).
Callers that already supply explicit custom facets keep those facets.

A failed split leaves the original question as the sole facet. Downstream
verify still requires every facet to be authorized; unverified facets abstain.
"""
from __future__ import annotations

import os
import re

# Test-only: skip multi-fact split and let callers loosen the facet verify gate.
DISABLE_FACETS_ENV = "VALHALLA_TEST_DISABLE_FACETS"

_TRAIL = re.compile(r"[\s.?]+$")
_SEPARATELY = re.compile(
    r"^(?P<stem>.+?)\s+separately\s+for\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s*$",
    re.IGNORECASE,
)
_BOTH = re.compile(
    r"^(?P<stem>.*?)\bboth\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s*$",
    re.IGNORECASE,
)
_ALONG = re.compile(
    r"^(?P<left>.+?)\s+(?:along with|together with|as well as)\s+(?P<right>.+?)\s*$",
    re.IGNORECASE,
)
_LIST_THE_AND = re.compile(
    r"^(?P<pre>.*?)"
    r"(?P<verb>list|give|report|tell(?:\s+me)?|provide|name|identify)\s+"
    r"(?P<a>the\s+.+?)\s+and\s+"
    r"(?P<b>(?:the\s+)?.+?)"
    r"(?P<comp>\s+(?:for|when|while|during|on|in|under)\s+.+)?\s*$",
    re.IGNORECASE,
)
# Preamble + left interrogative/request, then "and" + a second requested fact.
_AND_WHICH = re.compile(
    r"^(?P<pre>.*?)"
    r"(?P<left>(?:what|which|who|where|when|how|give|list|report|tell(?:\s+me)?|provide|name|identify)\b.+?)"
    r"\s+and\s+"
    r"(?P<right>(?:which|what|who|where|when|how|the|its|their|his|her|a|an|my|your|our)\b.+?)\s*$",
    re.IGNORECASE,
)
_CHINESE_AND = re.compile(r"^(?P<left>.+?)(?:以及|及其)(?P<right>.+?)\s*$")
_VERB = re.compile(
    r"\b(give|list|report|tell(?:\s+me)?|provide|name|identify|what|which)\b",
    re.IGNORECASE,
)



# Coordinated lexicalized pairs that are one noun phrase, not two facts.
_BINOMIALS = {
    ("terms", "conditions"), ("rules", "regulations"), ("laws", "regulations"),
    ("supply", "demand"), ("black", "white"), ("pros", "cons"),
    ("rights", "responsibilities"), ("goods", "services"),
    ("losses", "gains"), ("input", "output"),
}

def _trim(text: str) -> str:
    return _TRAIL.sub("", (text or "").strip()).strip()


def _join_stem(stem: str, clause: str) -> str:
    stem = stem.strip()
    clause = clause.strip()
    if not stem:
        return clause
    if clause[:1].isupper() and not stem.endswith((",", ":", ";")):
        return clause
    if stem.lower().endswith(("both", "and")):
        stem = re.sub(r"\b(both|and)\s*$", "", stem, flags=re.IGNORECASE).strip()
    lead = re.match(
        r"^(Tell me|Give|List|Report|Provide|Name|Identify|What|Which)\b",
        stem, re.IGNORECASE,
    )
    if lead and re.match(r"^(the|its|their|his|her|a|an|my|your|our)\b", clause, re.IGNORECASE):
        return f"{lead.group(1)} {clause}"
    if stem.endswith((",", ":", ";")):
        return f"{stem} {clause}".strip()
    return f"{stem} {clause}".strip() if stem else clause


def _inherit_verb(pre: str, left: str, right_clause: str) -> str:
    pre = pre or ""
    verb = _VERB.search(left)
    if verb and re.match(r"^(the|its|their|his|her|a|an|my|your|our)\b", right_clause, re.IGNORECASE):
        return f"{pre}{verb.group(1)} {right_clause}".strip()
    return f"{pre}{right_clause}".strip()



def _is_binomial(left: str, right: str) -> bool:
    def last_content(text):
        tokens = [t.casefold() for t in re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text)]
        return tokens[-1] if tokens else ""
    def first_content(text):
        tokens = [t.casefold() for t in re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text)]
        # skip leading determiners
        while tokens and tokens[0] in {"the", "a", "an", "its", "their", "his", "her", "my", "your", "our"}:
            tokens = tokens[1:]
        return tokens[0] if tokens else ""
    return (last_content(left), first_content(right)) in _BINOMIALS


def _looks_like_difference(question: str) -> bool:
    return bool(re.search(r"\b(difference|differences|compare|comparison|versus|vs\.?|between)\b", question, re.I))


def _split_interrogative_sentences(question: str) -> tuple[str, ...] | None:
    parts = [p.strip() for p in re.split(r"(?<=[?])\s+", question.strip()) if p.strip()]
    if len(parts) < 2:
        return None
    interrog = re.compile(r"^(?:please\s+)?(?:what|which|who|whom|where|when|how|why)\b", re.I)
    if all(interrog.search(_trim(p)) or interrog.search(p) for p in parts):
        cleaned = tuple(_trim(p) for p in parts)
        if len(cleaned) >= 2 and len(set(c.casefold() for c in cleaned)) >= 2:
            return cleaned
    return None


def split_question(question: str) -> tuple[str, ...]:
    """Return one or more facet questions derived from *question* wording."""
    raw = (question or "").strip()
    q = _trim(raw)
    if not q:
        return (raw,) if raw else ("",)

    interrogatives = _split_interrogative_sentences(q) or _split_interrogative_sentences(raw)
    if interrogatives:
        return interrogatives

    if _looks_like_difference(q):
        return (_trim(q),)

    m = _SEPARATELY.fullmatch(q)
    if m:
        stem, a, b = m.group("stem").strip(), m.group("a").strip(), m.group("b").strip()
        return (_trim(f"{stem} for {a}"), _trim(f"{stem} for {b}"))

    m = _BOTH.search(q)
    if m:
        stem = m.group("stem").strip()
        a = m.group("a").strip()
        b = m.group("b").strip()
        left = _join_stem(stem, a)
        right = _join_stem(stem, b)
        if left and right and left.lower() != right.lower() and not _is_binomial(left, right):
            return (_trim(left), _trim(right))

    m = _ALONG.fullmatch(q)
    if m:
        left = m.group("left").strip()
        right = m.group("right").strip()
        return (_trim(left), _trim(_join_stem(left, right)))

    m = _AND_WHICH.fullmatch(q)
    if m:
        pre = m.group("pre") or ""
        left = (pre + m.group("left")).strip()
        right_clause = m.group("right").strip()
        right = _inherit_verb(pre, m.group("left"), right_clause)
        if left.lower() != right.lower() and not _is_binomial(m.group("left"), m.group("right")):
            return (_trim(left), _trim(right))

    m = _LIST_THE_AND.fullmatch(q)
    if m:
        pre = m.group("pre") or ""
        verb = m.group("verb")
        a = m.group("a").strip()
        b = m.group("b").strip()
        if not b.lower().startswith("the "):
            b = "the " + b
        comp = (m.group("comp") or "").strip()
        left = f"{pre}{verb} {a} {comp}".strip()
        right = f"{pre}{verb} {b} {comp}".strip()
        if left.lower() != right.lower() and not _is_binomial(a, b):
            return (_trim(left), _trim(right))

    m = _CHINESE_AND.fullmatch(q)
    if m:
        left, right = m.group("left").strip(), m.group("right").strip()
        if left and right:
            return (_trim(left), _trim(right))

    return (_trim(q),)


def facets_disabled() -> bool:
    """Temporary test switch. Product default stays on (facets enabled)."""
    return os.environ.get(DISABLE_FACETS_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def requested_facets(question: str, explicit=()) -> tuple[str, ...]:
    """Facets to verify. Custom caller facets are kept; default/self facets may split."""
    if facets_disabled():
        return (_trim(question),) if (question or "").strip() else ()
    if explicit:
        values = tuple(item for item in explicit if isinstance(item, str) and item.strip())
        if not values:
            return split_question(question)
        if values == (question,) or (len(values) == 1 and values[0].strip() == question.strip()):
            return split_question(question)
        return values
    return split_question(question)