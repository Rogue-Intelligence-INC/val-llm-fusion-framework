"""Selection adjudication is not replaced by a module-winner side path."""
from __future__ import annotations

import unittest

from valhalla_server.multi_strength import compare_multi_strength


class ModuleWinnerAdjudicationTests(unittest.TestCase):
    def test_selection_field_not_replaced_by_module_winner(self):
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
                "kind": "integrated_energy_field",
                "sequence_kind": "selection_options",
                "winner_indexes": [10, 11],
                "winner_label": None,
                "winner_signal_id": "sig_folded_set",
                "ranked_indexes": [10, 11],
                "n_groups": 4,
                "n_modules": 2,
                "decisive": True,
                "set_folded": True,
                "adjudication_mode": "multi_strong_set",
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
        self.assertEqual(adj.get("kind"), "selection_option_field")
        self.assertNotEqual(field.get("sequence_kind"), "signal_modules")
        self.assertEqual(adj.get("adjudication_mode"), "multi_strong_set")
        self.assertTrue(adj.get("set_folded"))
        self.assertEqual(adj.get("winner_indexes"), [10, 11])
        self.assertFalse(adj.get("anti_contamination"))


if __name__ == "__main__":
    unittest.main()
