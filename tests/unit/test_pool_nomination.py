"""Write-pool nomination: probe ⊕ Valhalla signal channels."""
from __future__ import annotations

import unittest

from valhalla_server.pool_nomination import (
    nominate_write_pool_indexes,
    probe_dark_field_indexes,
    selection_member_indexes,
)


class PoolNominationTests(unittest.TestCase):
    def test_selection_probe_dark_second_half_nominated(self):
        """Selection Q + probe only on first half → dark second half enters pool."""
        corpus = [f"china line {i}" for i in range(20)] + [f"ginsburg line {i}" for i in range(20)]
        question = (
            "Answer with A, B, C, or D.\n"
            "Question: What follows from the two documents?\n"
            "A. China ART alone shows discrimination.\n"
            "B. Ginsburg on nation and law.\n"
            "C. China blocks egg freezing for legal reasons.\n"
            "D. Ginsburg on maternity leave.\n"
        )
        responses = {2: 7.0, 3: 7.0, 4: 7.0}
        field = probe_dark_field_indexes(question, corpus, responses)
        methods = {method for _, method in field}
        self.assertIn("valhalla_field_signal", methods)
        dark_indexes = [index for index, _ in field]
        self.assertTrue(any(index >= 20 for index in dark_indexes), dark_indexes)
        self.assertFalse(any(index in responses for index in dark_indexes))

        nominated = nominate_write_pool_indexes(question, corpus, responses)
        by_method = {}
        for index, method in nominated:
            by_method.setdefault(method, []).append(index)
        self.assertIn("multi_strength_signal", by_method)
        self.assertIn("valhalla_field_signal", by_method)
        self.assertTrue(any(index >= 20 for index in by_method["valhalla_field_signal"]))

    def test_non_selection_skips_field_dark(self):
        corpus = [f"needle {i}" for i in range(40)]
        question = "What is the special magic number buried in the haystack?"
        responses = {1: 5.0, 2: 5.0}
        self.assertEqual(probe_dark_field_indexes(question, corpus, responses), [])
        nominated = nominate_write_pool_indexes(question, corpus, responses)
        self.assertFalse(any(method == "valhalla_field_signal" for _, method in nominated))

    def test_sequence_corpus_skips_field_dark_without_selection_cue(self):
        corpus = [
            "VAR AAA = 1",
            "VAR BBB = VAR AAA",
            "VAR CCC = VAR BBB",
            "noise",
            "VAR XXXXX = 9",
            "VAR YYYYY = VAR XXXXX",
            "VAR ZZZZZ = VAR YYYYY",
        ] + [f"pad {i}" for i in range(20)]
        question = "What is the value of VAR ZZZZZ?"
        responses = {4: 2.0, 5: 2.0, 6: 2.0}
        self.assertEqual(probe_dark_field_indexes(question, corpus, responses), [])

    def test_selection_members_require_corpus_grounding(self):
        choice_signals = {
            "is_choice": True,
            "option_only": True,
            "option_groups": [
                {"label": "A", "member_indexes": [], "strength": 10.0},
                {"label": "B", "member_indexes": [3, 4], "strength": 8.0},
            ],
            "selection_field": {
                "winner_label": "B",
                "winner_indexes": [3, 4],
                "ranked_indexes": [3, 4],
                "groups": [
                    {"label": "A", "member_indexes": []},
                    {"label": "B", "member_indexes": [3, 4]},
                ],
            },
        }
        members = selection_member_indexes(choice_signals)
        self.assertEqual([index for index, _ in members], [3, 4])
        self.assertTrue(all(method == "selection_option_signal" for _, method in members))

        empty = selection_member_indexes({
            "option_groups": [
                {"label": "A", "member_indexes": []},
                {"label": "B", "member_indexes": []},
            ],
            "selection_field": {"winner_label": None, "ranked_indexes": [], "groups": []},
        })
        self.assertEqual(empty, [])

    def test_lit_coverage_near_full_skips_dark(self):
        corpus = [f"line {i}" for i in range(20)]
        question = "Pick one:\nA. One\nB. Two\nC. Three\nD. Four\n"
        # Positives span most of the corpus → no dark rescue.
        responses = {i: 1.0 for i in range(0, 16)}
        self.assertEqual(probe_dark_field_indexes(question, corpus, responses), [])


if __name__ == "__main__":
    unittest.main()
