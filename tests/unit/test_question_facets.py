"""Facet split and multi-fact release policy. No hardcoded answers or item IDs in production code."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from valhalla_server.fate_step_correction import first_correction, release_corrected, second_correction
from valhalla_server.question_facets import requested_facets, split_question

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO.parent / "VAL-LLM-BOOST-FRAMEWORK" / "tests" / "fixtures" / "evidence_completion_holdout_2026-11-19.json"


class SplitHoldoutQuestions(unittest.TestCase):
    def test_multi_fact_holdout_questions_split_and_singles_do_not(self):
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        expected_n = {
            "v01": 1, "v02": 1, "v03": 2, "v04": 1,
            "c01": 2, "c02": 2, "c03": 2, "c04": 2,
            "m01": 1, "m02": 2, "m03": 1, "m04": 1,
        }
        for case in data["cases"]:
            parts = split_question(case["question"])
            self.assertEqual(len(parts), expected_n[case["id"]], (case["id"], parts))
            if expected_n[case["id"]] == 2:
                self.assertTrue(all(p != case["question"].rstrip("?. ") for p in parts), case["id"])

    def test_custom_facets_are_kept_and_default_self_facet_may_split(self):
        q = "Tell me both the Cove repeater field calibration code and its maximum transmit power."
        self.assertEqual(requested_facets(q, ("custom A", "custom B")), ("custom A", "custom B"))
        self.assertEqual(len(requested_facets(q, (q,))), 2)
        self.assertEqual(len(requested_facets(q, ())), 2)

    def test_v04_conflict_wording_is_not_split_on_a_generic_and(self):
        q = "What single firmware can be established as approved for Briar Bridge H-2 revision 5.7 under the release ballots' authority?"
        self.assertEqual(len(split_question(q)), 1)


class MultiFactRelease(unittest.TestCase):
    def test_two_authorized_sources_keep_both_facts_through_second_correction(self):
        corpus = [
            "For a wall installation, use mounting bracket MNT-47 on Lumen-4.",
            "The field pairing profile for Lumen-4 is JOIN-82.",
        ]
        trace = {
            "decision": "answer",
            "reason": "all_facets_fate_verified",
            "question": "what mount and which pairing profile",
            "facets": [
                {"question": "what mount", "decision": "answer", "source_index": 0},
                {"question": "which pairing profile", "decision": "answer", "source_index": 1},
            ],
        }
        sources, evidence = first_correction(trace, corpus)
        self.assertEqual(sources, [0, 1])
        thought = "Use mounting bracket MNT-47 and pairing profile JOIN-82."
        cleaned = second_correction(thought, corpus, sources)
        self.assertIn("MNT-47", cleaned)
        self.assertIn("JOIN-82", cleaned)

        def proposal(_q, _p, ev):
            return {"decision": "complete", "answer": thought, "sources": [e["id"] for e in ev]}

        release = release_corrected(trace, corpus, proposal)
        self.assertEqual(release["decision"], "answer")
        self.assertIn("MNT-47", release["answer"])
        self.assertIn("JOIN-82", release["answer"])
        self.assertEqual(release["model_thought"], thought)
        self.assertEqual([s["action"] for s in release["steps"]], ["valhalla_correct", "model_thought", "valhalla_correct"])

    def test_partial_missing_fact_abstains_and_does_not_use_full_document_fallback(self):
        corpus = [
            "The Cove repeater field calibration setting is CAL-72.",
            "Unrelated installation note about LINK-29.",
        ]
        trace = {
            "decision": "abstain",
            "reason": "one_or_more_facets_unverified",
            "question": "Tell me both the calibration code and its maximum transmit power.",
            "facets": [
                {"question": "calibration code", "decision": "answer", "source_index": 0},
                {"question": "maximum transmit power", "decision": "abstain", "source_index": None},
            ],
        }
        sources, evidence = first_correction(trace, corpus)
        self.assertEqual(sources, [0])
        sources_fb, _ = first_correction(trace, corpus, legacy_full_fallback=True)
        # New path does not promote the second line as authorized coverage.
        self.assertEqual(sources, [0])
        release = release_corrected(trace, corpus, lambda *_: {"decision": "complete", "answer": "CAL-72", "sources": [0]})
        # First-correction does not promote the missing-fact line via
        # full-document fallback. Emission is withheld; the model still thinks.
        self.assertEqual(release["decision"], "abstain")
        self.assertEqual(release["reason"], "one_or_more_facets_unverified")
        self.assertEqual(release["steps"][1]["action"], "model_thought")
        self.assertIn("CAL-72", release["steps"][1]["answer"])
        self.assertFalse(release["steps"][0]["legacy_full_fallback"])

    def test_no_hardcoded_question_ids_in_production_split_module(self):
        src = (REPO / "valhalla_server" / "question_facets.py").read_text(encoding="utf-8")
        for qid in ("c01", "c02", "c03", "c04", "m02", "v03"):
            self.assertNotIn(qid, src)



class FacetHeuristicNegatives(unittest.TestCase):
    """These cases are independent of the 42-item eval set."""

    def test_does_not_split_unrelated_and_in_a_clause(self):
        q = "What single firmware can be established as approved under the North and South ballots' authority?"
        self.assertEqual(len(split_question(q)), 1)

    def test_does_not_split_difference_between(self):
        self.assertEqual(len(split_question("What is the difference between revision 2.3 and revision 2.4?")), 1)
        self.assertEqual(len(split_question("Compare the North and South release ballots.")), 1)

    def test_does_not_split_terms_and_conditions(self):
        q = "List the terms and conditions for installing a Cove repeater on site."
        self.assertEqual(len(split_question(q)), 1)

    def test_does_not_split_incomplete_or_unrelated_fragments(self):
        self.assertEqual(len(split_question("What about the")), 1)
        self.assertEqual(len(split_question("Tell me more.")), 1)
        self.assertEqual(len(split_question("Go to the store and then wait.")), 1)

    def test_does_not_split_a_followup_that_is_not_a_question(self):
        q = "What is the approved firmware? Please cite the source."
        self.assertEqual(len(split_question(q)), 1)

    def test_does_not_merge_mutually_exclusive_versions_into_two_answers(self):
        # A single conflict question stays one facet so verify can see the clash.
        q = "What single firmware can be established as approved for revision 5.7 when the ballots conflict?"
        self.assertEqual(len(split_question(q)), 1)

    def test_splits_two_complete_interrogative_sentences(self):
        q = "How many engineers did I lead when I started? How many engineers do I lead now?"
        parts = split_question(q)
        self.assertEqual(len(parts), 2)
        self.assertIn("started", parts[0].lower())
        self.assertIn("now", parts[1].lower())

    def test_time_update_with_both_splits(self):
        q = "Tell me both the follower count last May and its current follower count."
        parts = split_question(q)
        self.assertEqual(len(parts), 2)

    def test_similar_entities_along_with_still_split(self):
        q = "Give the Lumen-4 wall bracket along with the wall bracket for Lumen-4S."
        self.assertEqual(len(split_question(q)), 2)


if __name__ == "__main__":
    unittest.main()
