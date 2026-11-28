"""Write-pool nomination: probe ⊕ Valhalla module signals (one pool)."""
from __future__ import annotations

import unittest

from valhalla_server.pool_nomination import (
    build_module_energy_field,
    detect_signal_modules,
    energy_path_indexes,
    module_as_integrated_energy_field,
    nominate_write_pool_indexes,
    selection_member_indexes,
    structure_complexity_energy,
)


class PoolNominationTests(unittest.TestCase):
    def test_repeated_header_splits_china_and_ginsburg_modules(self):
        corpus = (
            ["Analysis of legal article", "Abstract"]
            + [f"china body {i} " + ("word " * 20) for i in range(20)]
            + ["Analysis of legal article"]
            + [f"ginsburg body {i} " + ("word " * 20) for i in range(20)]
        )
        modules = detect_signal_modules(corpus)
        self.assertEqual(len(modules), 2)
        self.assertEqual(modules[0][0], 0)
        self.assertEqual(modules[1][0], 22)
        field = build_module_energy_field(corpus, {2: 7.0, 3: 7.0})
        self.assertEqual(field["n_modules"], 2)
        spans = [tuple(r["span"]) for r in field["regions"]]
        self.assertIn(modules[0], spans)
        self.assertIn(modules[1], spans)
        # Distinct module signal ids.
        ids = {r["signal_id"] for r in field["regions"]}
        self.assertEqual(len(ids), 2)

    def test_modules_enter_single_pool_without_dark_channel(self):
        corpus = (
            ["Analysis of legal article"]
            + [f"china {i}" for i in range(15)]
            + ["Analysis of legal article"]
            + [f"ginsburg {i}" for i in range(15)]
        )
        question = "Pick one:\nA. One\nB. Two\nC. Three\nD. Four\n"
        responses = {2: 7.0, 3: 7.0}
        nominated = nominate_write_pool_indexes(question, corpus, responses)
        methods = {method for _, method in nominated}
        self.assertIn("module_signal", methods)
        self.assertNotIn("valhalla_field_signal", methods)
        self.assertIn("multi_strength_signal", methods)

    def test_non_repeated_header_stays_one_module(self):
        corpus = [f"needle {i}" for i in range(40)]
        self.assertEqual(detect_signal_modules(corpus), [(0, 39)])
        self.assertIsNone(module_as_integrated_energy_field(corpus, {1: 7.0}))

    def test_module_projects_to_global_winner_contract(self):
        corpus = (
            ["Analysis of legal article"]
            + [f"china {i}" for i in range(15)]
            + ["Analysis of legal article"]
            + [f"ginsburg {i}" for i in range(15)]
        )
        field = module_as_integrated_energy_field(corpus, {2: 7.0, 3: 7.0})
        self.assertIsNotNone(field)
        self.assertEqual(field["kind"], "integrated_energy_field")
        self.assertEqual(field["sequence_kind"], "signal_modules")
        self.assertGreaterEqual(field["n_groups"], 2)
        self.assertTrue(field["winner_indexes"])
        self.assertTrue(field["ranked_indexes"])
        # Losing module members stay in ranked set for 反污染 exclude.
        self.assertGreater(len(field["ranked_indexes"]), len(field["winner_indexes"]))
        self.assertTrue(all(
            field["index_signal_ids"].get(i) == field["winner_signal_id"]
            for i in field["winner_indexes"]
        ))

    def test_selection_members_require_corpus_grounding(self):
        choice_signals = {
            "option_groups": [
                {"label": "A", "member_indexes": []},
                {"label": "B", "member_indexes": [3, 4]},
            ],
            "selection_field": {
                "winner_label": "B",
                "ranked_indexes": [3, 4],
                "groups": [
                    {"label": "A", "member_indexes": []},
                    {"label": "B", "member_indexes": [3, 4]},
                ],
            },
        }
        members = selection_member_indexes(choice_signals)
        self.assertEqual([index for index, _ in members], [3, 4])

    def test_weak_link_high_completeness_energy(self):
        corpus = [f"china {i}" for i in range(20)] + [f"ginsburg {i}" for i in range(40)]
        native = {2: 10.0, 3: 10.0, 4: 10.0}
        lit = structure_complexity_energy((0, 19), corpus, native)
        dark = structure_complexity_energy((20, 59), corpus, native)
        self.assertGreater(dark["energy"], lit["energy"])

    def test_path_indexes_rank_by_signal_energy_not_even_spacing(self):
        corpus = [f"short {i}" for i in range(10)]
        corpus[2] = "x" * 400
        corpus[7] = "y" * 50
        native = {7: 9.0}
        picks = energy_path_indexes((0, 9), corpus, native=native, region_energy=60.0)
        self.assertEqual(picks[0], 7)
        self.assertIn(2, picks)
        self.assertNotEqual(picks[:3], [0, 4, 9])


if __name__ == "__main__":
    unittest.main()
