"""Fate passive answer-set recognition (not looks_like)."""
from __future__ import annotations

import unittest

from valhalla_server.fate_answer_set import (
    SET_DISCRETE,
    SET_OPEN,
    detect_fate_answer_set,
)


class FateAnswerSetTests(unittest.TestCase):
    def test_marked_options_become_discrete_set(self):
        question = (
            "Which claim?\n"
            "A. maternity leave alone\n"
            "B. sex discrimination under law\n"
            "C. unrelated weather\n"
            "D. ginsburg brief on Struck\n"
        )
        corpus = [
            "Ginsburg does not support providing maternity leave for women alone.",
            "Sex discrimination by the nation and the law.",
        ]
        out = detect_fate_answer_set(question, corpus, responses={0: 2.0, 1: 1.0})
        self.assertEqual(out["set_kind"], SET_DISCRETE)
        self.assertTrue(out["needs_llm_process"])
        self.assertGreaterEqual(out["confidence"], 0.5)
        self.assertTrue(str(out["formula"]).startswith("fate_passive_multi_peak_complementarity_v"))

    def test_multi_peak_without_labels_is_open_or_fuzzy(self):
        question = "What special magic number appears in the notes?"
        corpus = [
            "The special magic number is 42.",
            "Another strong cue points at 42 again.",
            "Unrelated weather report.",
        ]
        out = detect_fate_answer_set(question, corpus, responses={0: 5.0, 1: 4.5})
        self.assertIn(out["set_kind"], {SET_OPEN, "fuzzy_opposition"})
        self.assertTrue(out["needs_llm_process"])
        self.assertGreaterEqual(out["n_peaks"], 2)

    def test_freeform_still_gets_open_set_for_llm_process(self):
        out = detect_fate_answer_set(
            "Summarize the document briefly.",
            ["Only one quiet line about rain."],
            responses={0: 0.2},
        )
        self.assertEqual(out["set_kind"], SET_OPEN)
        self.assertTrue(out["needs_llm_process"])

    def test_unlabeled_survey_list_becomes_discrete_via_signal_seed(self):
        question = (
            "How did you hear about us?\n"
            "Search engine\n"
            "Social media\n"
            "Friend or colleague\n"
            "Online ad"
        )
        out = detect_fate_answer_set(
            question,
            ["Signup: Friend or colleague referred me."],
            responses={0: 2.0},
        )
        self.assertEqual(out["set_kind"], SET_DISCRETE)
        self.assertEqual(out.get("options_scheme"), "plain_list")
        self.assertGreaterEqual(len((out.get("options_seed") or {}).get("options") or []), 3)


if __name__ == "__main__":
    unittest.main()
