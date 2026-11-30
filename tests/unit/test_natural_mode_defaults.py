"""Full-chain guard for the default natural Fate structure-field mode."""
import os
import unittest
from unittest import mock

from valhalla_server import bound_fate


class NaturalStructureChainTests(unittest.TestCase):
    def test_natural_chain_from_entry_to_grounded_answer(self):
        field = {
            "probe_calls": [
                {"purpose": "fate_structure_signal_assign", "ok": True},
                {"purpose": "fate_structure_answer_read", "ok": True},
            ],
            "constraint": {
                "source": "field_score_plus_signal_retrieval_plus_exact_identifier",
                "anchor": "north-24",
                "winner_id": 0,
                "gap": 0.6,
            },
            "answer_assignment": {"answer": "PR-318"},
        }
        binding = {"bound": True, "model": "qwen2.5-0.5b"}
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch("valhalla_server.bound_fate.status", return_value=binding), \
             mock.patch(
                 "valhalla_server.structure_signal_field.assign_and_compute",
                 return_value=({0: 8.0}, field),
             ) as assign, \
             mock.patch("valhalla_server.bound_fate.score_lines") as legacy_probe:
            row, returned = bound_fate.infer_question(
                {"corpus": ["The approved probe for North-24 is PR-318."]},
                "What is the approved probe for North-24?",
            )

        assign.assert_called_once()
        legacy_probe.assert_not_called()
        self.assertEqual(row["answer"], "PR-318")
        self.assertEqual(row["retrieval_corpus_idx"], 0)
        self.assertEqual(row["fog_decision"]["reason"], "bound_model_ready")
        self.assertEqual(row["probe_calls"], field["probe_calls"])
        self.assertEqual(row["structure_signal_field"], field)
        self.assertEqual(returned["model_binding"], binding)


if __name__ == "__main__":
    unittest.main()
