"""Ungrounded options fall back to the global module winner path."""
from __future__ import annotations

import unittest

from valhalla_server.multi_strength import compare_multi_strength


class ModuleWinnerAdjudicationTests(unittest.TestCase):
    def test_ungrounded_options_use_module_integrated_field(self):
        corpus = (
            ["Analysis of legal article"]
            + [f"china body {i} " + ("word " * 20) for i in range(15)]
            + ["Analysis of legal article"]
            + [f"ginsburg body {i} " + ("word " * 20) for i in range(20)]
        )
        choice_signals = {
            "is_choice": True,
            "option_only": True,
            "options": {
                "is_choice": True,
                "scheme": "latin",
                "options": ["A", "B", "C", "D"],
                "option_texts": {
                    "A": "China only claim that is not in the corpus body.",
                    "B": "Another ungrounded option body about discrimination.",
                    "C": "Third ungrounded option about eggs.",
                    "D": "Fourth ungrounded option about maternity leave alone.",
                },
            },
            "selection_field": {
                "winner_indexes": [],
                "winner_label": None,
                "ranked_indexes": [],
                "n_groups": 4,
                "decisive": False,
            },
            "option_groups": [],
        }
        multi = compare_multi_strength(
            "Pick one:\nA. One\nB. Two\nC. Three\nD. Four\n",
            corpus,
            responses={2: 10.0, 3: 10.0},
            choice_signals=choice_signals,
        )
        adj = multi.get("field_adjudication") or {}
        field = multi.get("energy_field") or {}
        self.assertEqual(adj.get("kind"), "integrated_energy_field")
        self.assertEqual(field.get("sequence_kind"), "signal_modules")
        self.assertTrue(adj.get("winner_indexes"))
        self.assertTrue(adj.get("anti_contamination"))
        self.assertGreaterEqual(adj.get("n_groups") or 0, 2)
        # China probe lines are ranked but not on the Ginsburg winner path.
        winner = set(adj.get("winner_indexes") or [])
        self.assertFalse({2, 3} & winner)


if __name__ == "__main__":
    unittest.main()
