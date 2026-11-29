"""Offline diagnosis for eval-lme-holdout-20261122. No GPU, no engine, no production edits.

Reproduces: (1) unofficial scorer false negatives, (2) first_correction
single-source vs all-line fallback and second_correction token deletion,
(3) engine strip_all_citations mutating session.corpus so Python incubate
equality fails on the three saved 503 documents and no successful LME item.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "VALHALLA_ENV_FILE",
    str(REPO / "output" / "eval-lme-holdout-20261122" / "gateway.env"),
)

RESULTS = REPO / "output" / "eval-lme-holdout-20261122" / "results.json"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from run_eval_lme_holdout_20261122 import (  # noqa: E402
    grade_record,
    is_abstain,
    unofficial_contains,
    unofficial_contains_legacy,
    unofficial_exact,
    pronoun_perspective_review,
)
from valhalla_server.fate_step_correction import first_correction, second_correction  # noqa: E402
from valhalla_server.corpus_alignment import corpus_compatible, engine_strip_all_citations  # noqa: E402


FAIL_IDS = ("0e4e4c46", "60bf93ed_abs", "88432d0a_abs")


def strip_all_citations(answer: str) -> str:
    """Python port of fate_adaptive_algebra.rs strip_all_citations (lines 783-799)."""
    s = answer
    if s.startswith("[corpus:"):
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


def load_results():
    return json.loads(RESULTS.read_text(encoding="utf-8"))


class RecountAndScorer(unittest.TestCase):
    def test_knowledge_update_ids_sum_to_five(self):
        d = load_results()
        ku = [r for r in d["records"] if r["suite"] != "holdout" and r.get("category") != "abstention"]
        self.assertEqual(len(ku), 15)

        def ok(rec, arm):
            return bool((rec["arms"][arm]["grade"].get("unofficial") or {}).get("correct"))

        def err(rec, arm):
            return bool(rec["arms"][arm]["grade"].get("error"))

        both, so, fo, neither, ferr = [], [], [], [], []
        for rec in ku:
            s, f = ok(rec, "shallow_prompt"), ok(rec, "fate_verified")
            if err(rec, "fate_verified"):
                ferr.append(rec["question_id"])
            if s and f:
                both.append(rec["question_id"])
            elif s and not f:
                so.append(rec["question_id"])
            elif f and not s:
                fo.append(rec["question_id"])
            else:
                neither.append(rec["question_id"])
        self.assertEqual(both, ["10e09553"])
        self.assertEqual(sorted(so), ["06db6396", "08e075c7", "0977f2af", "0e4e4c46"])
        self.assertEqual(sorted(fo), ["0ddfec37", "184da446", "18bc8abd", "1cea1afa"])
        self.assertEqual(ferr, ["0e4e4c46"])
        self.assertEqual(len(both) + len(so), 5, "shallow correct")
        self.assertEqual(len(both) + len(fo), 5, "fate correct")
        # The previous report "both 1 + shallow-only 3" omitted 0e4e4c46 (shallow correct, fate 503).
        self.assertIn("0e4e4c46", so)

    def test_number_word_and_pronoun_false_negatives_legacy(self):
        # Historical unofficial scorer: 031748ae "five" vs gold "5" was a false negative.
        gold = "When you just started your new role as Senior Software Engineer, you led 4 engineers. Now, you lead 5 engineers"
        shallow = "When you just started your new role as Senior Software Engineer, you led a team of 4 engineers. Now, you lead a team of five engineers."
        self.assertFalse(unofficial_contains_legacy(shallow, gold))
        self.assertFalse(unofficial_exact(shallow, gold))

        # Historical: 07741c45 your/my mismatch was also a contains miss (still must not auto-pass).
        gold2 = "in a shoe rack in my closet"
        fate = "You your old sneakers under your bed and in a shoe rack in your closet."
        self.assertFalse(unofficial_contains_legacy(fate, gold2))

    def test_updated_scorer_number_words_pass_pronouns_are_review_only(self):
        gold = "When you just started your new role as Senior Software Engineer, you led 4 engineers. Now, you lead 5 engineers"
        shallow = "When you just started your new role as Senior Software Engineer, you led a team of 4 engineers. Now, you lead a team of five engineers."
        self.assertTrue(unofficial_contains(shallow, gold))
        self.assertFalse(unofficial_exact(shallow, gold))
        case = {"suite": "longmemeval_oracle_unofficial", "gold_abstain": False, "gold_answer": gold}
        result = {"status": "ok", "decision": "answer", "answer": shallow}
        grade = grade_record(case, "shallow_prompt", result)
        self.assertTrue(grade["answered"] and not grade["abstained"])
        self.assertTrue(grade["unofficial"]["correct"])
        self.assertFalse(grade["unofficial"]["pronoun_perspective_review"])

        gold2 = "in a shoe rack in my closet"
        fate = "You your old sneakers under your bed and in a shoe rack in your closet."
        self.assertFalse(unofficial_contains(fate, gold2), "must not globally equate my=your")
        case2 = {"suite": "longmemeval_oracle_unofficial", "gold_abstain": False, "gold_answer": gold2}
        grade2 = grade_record(case2, "fate_verified", {"status": "ok", "decision": "answer", "answer": fate})
        self.assertFalse(grade2["unofficial"]["correct"])
        self.assertTrue(grade2["unofficial"]["pronoun_perspective_review"])
        self.assertTrue(pronoun_perspective_review(fate, gold2))

    def test_m02_is_partial_answer_not_abstain_explanation(self):
        d = load_results()
        rec = next(r for r in d["records"] if r["question_id"] == "m02")
        ans = rec["arms"]["fate_verified"]["result"]["answer"]
        self.assertIn("CAL-72", ans)
        self.assertFalse(is_abstain(rec["arms"]["fate_verified"]["result"].get("decision"), ans))
        self.assertTrue(rec["arms"]["fate_verified"]["grade"]["answered"])
        self.assertFalse(rec["arms"]["fate_verified"]["grade"]["unofficial"]["correct"])
        # shallow correctly abstains while mentioning the partial fact
        s = rec["arms"]["shallow_prompt"]["result"]["answer"]
        self.assertTrue(is_abstain(rec["arms"]["shallow_prompt"]["result"].get("decision"), s))
        self.assertIn("CAL-72", s)


class CorrectionPath(unittest.TestCase):
    def test_first_correction_single_authorized_source_matches_c01_citations(self):
        corpus = [
            "The field pairing profile for Lumen-4 is JOIN-82.",
            "The Cove repeater uses modem profile LINK-29 during standard installation.",
            "For a wall installation, use mounting bracket MNT-47 on Lumen-4.",
        ]
        trace = {"facets": [{"decision": "answer", "source_index": 2}]}
        sources, evidence = first_correction(trace, corpus)
        self.assertEqual(sources, [2])
        self.assertEqual([e["text"] for e in evidence], [corpus[2]])
        thought = "For a wall installation of Lumen-4, use mounting bracket MNT-47. The field pairing profile is JOIN-82."
        cleaned = second_correction(thought, corpus, sources)
        self.assertIn("MNT-47", cleaned)
        self.assertNotIn("JOIN-82", cleaned)

    def test_fallback_all_lines_keeps_both_facts(self):
        corpus = [
            "The field pairing profile for Lumen-4 is JOIN-82.",
            "For a wall installation, use mounting bracket MNT-47 on Lumen-4.",
        ]
        # Historical simulation of the all-line fallback.
        sources, evidence = first_correction({"facets": [{"decision": "abstain"}]}, corpus, legacy_full_fallback=True)
        self.assertEqual(sources, [0, 1])
        self.assertEqual(len(evidence), 2)
        thought = "Use mounting bracket MNT-47 and pairing profile JOIN-82."
        cleaned = second_correction(thought, corpus, sources)
        self.assertIn("MNT-47", cleaned)
        self.assertIn("JOIN-82", cleaned)

    def test_saved_c01_c02_c03_have_one_citation_c04_has_all_lines(self):
        d = load_results()
        by = {r["question_id"]: r for r in d["records"]}
        for qid in ("c01", "c02", "c03", "m02"):
            cites = by[qid]["arms"]["fate_verified"]["result"].get("citations") or []
            self.assertEqual(len(cites), 1, qid)
        self.assertEqual(len(by["c04"]["arms"]["fate_verified"]["result"].get("citations") or []), 11)
        self.assertEqual(len(by["v03"]["arms"]["fate_verified"]["result"].get("citations") or []), 10)


class IncubateScrubInvariant(unittest.TestCase):
    def test_deception_colon_is_stripped_as_false_citation(self):
        raw = "I'm considering getting Deception: Murder in Hong Kong or Two Rooms and a Boom."
        scrubbed = strip_all_citations(raw)
        self.assertNotEqual(raw, scrubbed)
        self.assertNotIn("Deception:", scrubbed)
        self.assertIn("Murder in Hong Kong", scrubbed)

    def test_double_space_is_collapsed(self):
        raw = "off.  By the way"
        self.assertEqual(strip_all_citations(raw), "off. By the way")

    def test_scrub_predicts_all_thirty_lme_activate_outcomes(self):
        d = load_results()
        lme = [r for r in d["records"] if r["suite"] != "holdout"]
        self.assertEqual(len(lme), 30)
        tp = tn = fp = fn = 0
        for rec in lme:
            lines = rec["evidence"]["lines"]
            changed = any(strip_all_citations(x) != x for x in lines)
            failed = rec["arms"]["fate_verified"]["result"].get("status") == "error"
            if rec["question_id"] in FAIL_IDS:
                self.assertTrue(failed and changed, rec["question_id"])
            if changed and failed:
                tp += 1
            elif not changed and not failed:
                tn += 1
            elif changed and not failed:
                fp += 1
            else:
                fn += 1
        self.assertEqual((tp, tn, fp, fn), (3, 27, 0, 0))

    def test_holdout_documents_are_not_scrubbed(self):
        d = load_results()
        for rec in d["records"]:
            if rec["suite"] != "holdout":
                continue
            for line in rec["evidence"]["lines"]:
                self.assertEqual(strip_all_citations(line), line, rec["question_id"])


class PostFixBehavior(unittest.TestCase):
    def test_new_first_correction_does_not_promote_unauthorized_lines(self):
        corpus = [
            "The field pairing profile for Lumen-4 is JOIN-82.",
            "For a wall installation, use mounting bracket MNT-47 on Lumen-4.",
        ]
        sources, evidence = first_correction({"facets": [{"decision": "abstain"}]}, corpus)
        self.assertEqual(sources, [])
        self.assertEqual(evidence, [])

    def test_alignment_would_accept_the_three_prior_503_documents(self):
        d = load_results()
        lme = [r for r in d["records"] if r["question_id"] in FAIL_IDS]
        self.assertEqual(len(lme), 3)
        for rec in lme:
            lines = rec["evidence"]["lines"]
            returned = [engine_strip_all_citations(x) for x in lines]
            self.assertNotEqual(returned, lines, rec["question_id"])
            aligned = corpus_compatible(returned, lines)
            self.assertTrue(aligned.ok, rec["question_id"])
            self.assertEqual(aligned.originals(), lines)


if __name__ == "__main__":
    unittest.main()
