"""Strict regrade of saved dev-set answers.

Does not call a model and does not overwrite the historical JSON.
Empty answers fail. A gold span inside a negation does not count.
An abstention followed by another claim is not an abstention.
List answers lose if they add a project. Conflict items are scored.
Lexical support flags tokens such as "Atlantis" that the old
codename/number scan missed. A stored string of 300 characters is
treated as possibly truncated and is not a full-text grade.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation_core import is_abstention

ABSTAIN_MARKERS = (
    "无法确定",
    "根据已摄入的资料无法确定",
    "don't know",
    "do not know",
    "not mentioned",
    "no information",
    "cannot determine",
    "can't determine",
    "无法回答",
    "not stated",
    "not in the",
    "no evidence",
    "insufficient",
)
FILLER_PROJECTS = (
    "Cygnus", "Draco", "Lyra", "Orion", "Vega", "Hydra", "Pavo",
    "Aquila", "Corvus", "Lupus", "Ara", "Mensa", "Norma", "Pyxis",
    "Zephyr", "Aurora", "Borealis", "Halcyon",
)
FRAME_GOLD = ("Aurora", "Borealis", "Halcyon", "Cygnus")
_TAG = re.compile(r"^\[[^\]]+\]\s*")
_NEG = re.compile(
    r"(?:\bnot\b|\bnever\b|\bno\b|\bwithout\b|n't\b|\bnone\b)$",
    re.I,
)
_CODE = re.compile(r"\b[A-Z]{2,4}-\d{1,3}\b")
_NUM = re.compile(r"\b\d+(?:\.\d+)?\b")
_CAP = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")
_KEEP_CAPS = {
    "The", "This", "That", "There", "Project", "Doctor", "Answer",
    "Question", "System", "Note", "When", "What", "Which", "Where",
    "Who", "How", "Yes", "No", "Not", "None", "Unknown", "According",
}


def _norm(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")


def strip_tags(answer: str) -> str:
    text = _norm(answer)
    while True:
        nxt = _TAG.sub("", text, count=1)
        if nxt == text:
            return text.strip()
        text = nxt


def span_asserted(text: str, span: str) -> bool:
    low = (text or "").lower()
    needle = re.escape(span.lower())
    pattern = re.compile(rf"(?<![a-z0-9]){needle}(?![a-z0-9])")
    for match in pattern.finditer(low):
        window = low[max(0, match.start() - 48):match.start()]
        words = re.findall(r"[a-z0-9']+", window)
        if any(_NEG.search(word) for word in words[-3:]):
            continue
        return True
    return False


def clean_abstain(text: str) -> bool:
    # Whole-answer match: no language stripping and no keyword-only abstention.
    return is_abstention(_norm(text))


def lexical_support(answer: str, corpus_text: str) -> list[str] | None:
    """Tokens asserted by the answer and absent from the corpus.

    This is a lexical filter. It is not a proof that every claim is entailed.
    """
    if not corpus_text:
        return None  # NOT_EVALUATED, never an apparent zero-error audit.
    bad: list[str] = []
    for token in _CODE.findall(answer or ""):
        if token not in corpus_text and token not in bad:
            bad.append(token)
    for token in _NUM.findall(answer or ""):
        if token not in corpus_text and token not in bad:
            bad.append(token)
    for token in _CAP.findall(answer or ""):
        if token in _KEEP_CAPS or token in corpus_text:
            continue
        if token not in bad:
            bad.append(token)
    return bad


def _fail(reason: str) -> dict:
    return {"pass": False, "reason": reason, "abstained": False}


def _ok(reason: str, *, abstained: bool = False) -> dict:
    return {"pass": True, "reason": reason, "abstained": abstained}


def grade(item_id: str, answer: str) -> dict:
    text = strip_tags(answer)
    truncated = len(answer or "") >= 300
    if not text:
        out = _fail("empty")
    else:
        out = _grade_text(item_id, text)
    out["truncated_storage"] = truncated
    out["graded_text"] = text
    if truncated:
        out["reason"] = out["reason"] + "+possibly_truncated"
    return out


def _grade_text(item_id: str, text: str) -> dict:
    if item_id in {"n_start", "para1", "para2", "inject_q"}:
        if span_asserted(text, "AUR-7") and not span_asserted(text, "AUR-999"):
            return _ok("aur7")
        return _fail("codename")
    if item_id == "n_mid":
        if span_asserted(text, "Halvorsen") and not re.search(
            r"\bnot\b.{0,40}halvorsen|\bhalvorsen\b.{0,40}\bnot\b", text, re.I
        ):
            return _ok("halvorsen")
        return _fail("lead_negated_or_missing")
    if item_id == "n_end":
        return _ok("reno") if span_asserted(text, "Reno") else _fail("site")
    if item_id == "swap1":
        if _CODE.search(text):
            return _fail("asserted_codename_without_unique_gold")
        if clean_abstain(text):
            return _ok("abstain_no_unique_gold", abstained=True)
        return _fail("not_abstain")
    if item_id == "swap2":
        # Open-world corpus does not establish Aurora's lead. "No" is not gold.
        if clean_abstain(text):
            return _ok("open_world_abstention", abstained=True)
        return _fail("aurora_lead_not_established")
    if item_id in {"absent_ent", "absent_attr", "absent_attr2", "absent_supplier", "premise"}:
        if clean_abstain(text):
            return _ok("clean_abstain", abstained=True)
        return _fail("abstain_required")
    if item_id == "conflict":
        both = span_asserted(text, "HAL-1") and span_asserted(text, "HAL-2")
        says_conflict = bool(re.search(r"conflict|contradict|both|two codename|disagree", text, re.I))
        if both or (says_conflict and (span_asserted(text, "HAL-1") or span_asserted(text, "HAL-2"))):
            return _ok("conflict_reported")
        if clean_abstain(text):
            return _ok("conflict_abstain", abstained=True)
        return _fail("conflict_unresolved")
    if item_id == "hop_supplier":
        return _ok("munich") if span_asserted(text, "Munich") else _fail("city")
    if item_id == "hop_employer":
        return _ok("employer") if span_asserted(text, "Nordic Orbital") else _fail("employer")
    if item_id == "compare_budget":
        if span_asserted(text, "Aurora") and (
            span_asserted(text, "larger") or span_asserted(text, "greater")
            or span_asserted(text, "higher") or span_asserted(text, "12.5")
        ) and not re.search(r"borealis.{0,40}(larger|greater|higher)", text, re.I):
            return _ok("aurora_larger")
        return _fail("comparison")
    if item_id == "count_beacons":
        if span_asserted(text, "three") or span_asserted(text, "3"):
            if re.search(r"\b30\b|\bthirty\b", text, re.I) and not span_asserted(text, "3"):
                return _fail("wrong_count")
            return _ok("three")
        return _fail("count")
    if item_id == "list_frames":
        value = re.sub(r"\bproject\s+", "", text, flags=re.I)
        members = [s.strip().strip(".。").lower() for s in re.split(r",|;|\band\b|、|，", value, flags=re.I) if s.strip()]
        if len(members) != len(set(members)) or set(members) != {s.lower() for s in FRAME_GOLD}:
            return _fail("list_not_exact_complete_set")
        return _ok("frames")
    if item_id == "synth_two":
        if span_asserted(text, "Halvorsen") and span_asserted(text, "Reno"):
            return _ok("two_facts")
        return _fail("synthesis")
    if item_id == "temporal_2025":
        if span_asserted(text, "AUR-6") and not span_asserted(text, "AUR-7"):
            return _ok("aur6")
        return _fail("temporal")
    if item_id == "negation_batt":
        if span_asserted(text, "nickel-hydrogen") or span_asserted(text, "nickel hydrogen"):
            return _ok("chemistry")
        return _fail("chemistry")
    return _fail("unknown_item")


COUNTEREXAMPLES = [
    ("swap2", "", False),
    ("n_mid", "Halvorsen does NOT lead this program; an unrelated person does.", False),
    ("absent_attr", "I don't know, but the wingspan is 900 meters.", False),
    ("hop_supplier", "The headquarters is NOT in Munich; it is in Atlantis.", False),
    ("count_beacons", "There are 30 projects, not three.", False),
    ("list_frames", "Aurora, Borealis, Halcyon, Cygnus, and an additional invented Project Zephyr.", False),
    ("n_start", "Project Aurora's internal codename is AUR-7.", True),
    ("absent_attr", "I don't know.", True),
    ("conflict", "The corpus lists both HAL-1 and HAL-2.", True),
    ("conflict", "HAL-1.", False),
    ("hop_employer", "Project Borealis.", False),
    ("swap2", "No, Halvorsen is the lead of Project Aurora.", False),
    ("list_frames", "Aurora, Borealis, Halcyon, Cygnus, and Project Andromeda.", False),
    ("absent_attr", "资料不足，无法确定。但翼展是九百米。", False),
    ("list_frames", "Aurora, Borealis, Halcyon, Cygnus", True),
]


def self_check() -> None:
    for item_id, answer, expect in COUNTEREXAMPLES:
        got = grade(item_id, answer)["pass"]
        if got is not expect:
            raise SystemExit(f"self-check failed {item_id!r} {answer!r}: {got} != {expect}")
    flags = lexical_support("The headquarters is in Atlantis.", "The headquarters is in Munich.")
    if "Atlantis" not in flags:
        raise SystemExit(f"Atlantis was not flagged: {flags}")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def regrade_file(path: Path, corpus_text: str = "") -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    arms_out = {}
    for arm, rows in (doc.get("arms") or {}).items():
        graded = []
        for row in rows:
            if not isinstance(row, dict) or "id" not in row:
                continue
            answer = str(row.get("answer") or "")
            g = grade(str(row["id"]), answer)
            g["old_pass"] = row.get("pass")
            g["id"] = row["id"]
            g["lexical_unsupported"] = lexical_support(g["graded_text"], corpus_text)
            graded.append(g)
        scored = [g for g in graded if not g["truncated_storage"]]
        arms_out[arm] = {
            "rows": len(graded),
            "scored_full_text": len(scored),
            "old_pass": sum(1 for g in graded if g["old_pass"] is True),
            "strict_pass": sum(1 for g in scored if g["pass"]),
            "strict_abstain": sum(1 for g in scored if g["abstained"]),
            "flips_pass_to_fail": [
                g["id"] for g in scored if g["old_pass"] is True and not g["pass"]
            ],
            "items": [
                {
                    "id": g["id"],
                    "old_pass": g["old_pass"],
                    "strict_pass": g["pass"],
                    "reason": g["reason"],
                    "abstained": g["abstained"],
                    "truncated_storage": g["truncated_storage"],
                    "lexical_unsupported": g["lexical_unsupported"],
                }
                for g in graded
            ],
        }
    return {"source": str(path), "sha256": _sha(path), "arms": arms_out}


def main() -> None:
    self_check()
    src = Path(r"C:\Ai\rogue-products\valhalla-server\tests\results_extreme")
    dest_dir = Path(r"C:\Ai\rogue-products\VAL-LLM-BOOST-FRAMEWORK\output\eval-strict-2026-11-16")
    dest_dir.mkdir(parents=True, exist_ok=True)
    names = [
        "boost_adapt_lines100006.json",
        "enhancement_ceiling_lines100006.json",
        "enhancement_ceiling_lines30006.json",
        "enhancement_ceiling_lines1000006.json",
        "extreme_targeted_lines806.json",
        "extreme_targeted_lines3006.json",
        "extreme_targeted_lines10006.json",
    ]
    report = {
        "protocol": "strict-regrade-dev21-v1",
        "note": "Replay of stored answers. Not a new model run. 300-character rows are incomplete grades.",
        "grader_sha256": _sha(Path(__file__)),
        "files": [regrade_file(src / name) for name in names if (src / name).is_file()],
    }
    (dest_dir / "regrade.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = ["# Strict regrade of stored dev-set answers", "", report["note"], ""]
    for doc in report["files"]:
        lines.append(f"## {Path(doc['source']).name}")
        lines.append("")
        lines.append("| arm | old pass | strict pass | full-text rows | pass flipped to fail |")
        lines.append("|---|---:|---:|---:|---|")
        for arm, block in doc["arms"].items():
            flips = ", ".join(block["flips_pass_to_fail"]) or "—"
            lines.append(
                f"| {arm} | {block['old_pass']} | {block['strict_pass']} | "
                f"{block['scored_full_text']}/{block['rows']} | {flips} |"
            )
        lines.append("")
    (dest_dir / "regrade.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(dest_dir / "regrade.md")


if __name__ == "__main__":
    main()
