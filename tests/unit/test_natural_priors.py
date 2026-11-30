"""Guards that the structure field carries no manual readout priors."""
import os
import unittest
from unittest import mock

from valhalla_server import field_retrieval, structure_signal_field


class LexicalPriorTests(unittest.TestCase):
    def test_no_manual_synonym_expansion(self):
        terms = field_retrieval._expanded_terms("alone maternity frozen")
        self.assertEqual(set(terms), {"alone", "maternity", "frozen"})
        self.assertNotIn("only", terms)
        self.assertNotIn("pregnancy", terms)

    def test_option_parser_is_pure_input_format(self):
        from valhalla_server import choice_signals

        query = "Choose one.\nA. first option\nB. second option\nC. third option"
        pairs = field_retrieval.parse_options(query)
        self.assertEqual(pairs, [
            ("A", "first option"),
            ("B", "second option"),
            ("C", "third option"),
        ])
        self.assertEqual(pairs, choice_signals.parse_marked_options(query))


class FieldEnergyTests(unittest.TestCase):
    def test_energy_is_assigned_score_only(self):
        field = {
            "signals": [
                {"id": 0, "signal_id": "s0", "line_index": 0, "score": 8.0, "text": "winner"},
                {"id": 1, "signal_id": "s1", "line_index": 1, "score": 1.0, "text": "runner"},
            ],
            "metrics": {},
        }
        structure_signal_field._apply_natural_constraint(field)
        self.assertEqual([row["energy"] for row in field["signals"]], [8.0, 1.0])
        for row in field["signals"]:
            self.assertNotIn("constraint_prior", row)
            self.assertNotIn("anchor", row)
            self.assertNotIn("retrieval_rank", row)
        self.assertEqual(field["constraint"]["source"], "field_score")
        self.assertEqual(field["constraint"]["gap"], 7.0)

    def test_named_entity_filters_eligible_windows_without_energy_bonus(self):
        field = {
            "signals": [
                {"id": 0, "signal_id": "s0", "line_index": 0, "score": 10.0, "text": "generic filler about growth"},
                {"id": 1, "signal_id": "s1", "line_index": 1, "score": 9.0, "text": "What is the code for vague-shear?"},
                {"id": 2, "signal_id": "s2", "line_index": 2, "score": 8.0, "text": "The code for vague-shear is 6440561."},
            ],
            "metrics": {},
        }
        structure_signal_field._apply_natural_constraint(
            field, anchor="vague-shear", query_echo="what is the code for vague-shear?"
        )
        self.assertEqual(
            [(row["id"], row["energy"]) for row in field["signals"]],
            [(2, 8.0), (0, 10.0), (1, 9.0)],
        )
        self.assertEqual(field["constraint"]["eligible_ids"], [2])
        winner, abstain = structure_signal_field._field_readout(field)
        self.assertEqual(winner["id"], 2)
        self.assertEqual(abstain, {})

    def _run_field(self, question, scores_by_text, read_result=None):
        corpus = [
            "The approved probe for North-24 is PR-318.",
            "An unrelated line with no answer in it.",
        ]

        def assign(_query, batch):
            scores = {
                unit["id"]: scores_by_text(unit["text"])
                for unit in batch
            }
            return scores, {"ok": True}

        read_result = read_result if read_result is not None else (
            {"answer": "PR-318"}, {"ok": True}
        )
        token_count = mock.Mock(side_effect=lambda text: max(1, (len(text) + 3) // 4))
        with mock.patch.dict(
            os.environ, {"VALHALLA_DYNAMIC_SIGNAL_PAGING": "0"}, clear=True
        ), \
             mock.patch.object(structure_signal_field, "_enabled", return_value=True), \
             mock.patch.object(structure_signal_field.model_binding, "token_count",
                               token_count), \
             mock.patch.object(structure_signal_field, "status",
                               return_value={"bound": True, "model": "fake"}), \
             mock.patch.object(structure_signal_field, "_assign_batch",
                               side_effect=assign), \
             mock.patch.object(structure_signal_field, "_read_field_answer",
                               return_value=read_result) as reader:
            _, field = structure_signal_field.assign_and_compute(
                question, corpus, cache={}
            )
        return field, reader

    def test_readout_is_not_phrase_routed(self):
        question = "Give the approved probe for North-24."
        field, reader = self._run_field(
            question,
            lambda text: 9.0 if "approved probe" in text else 1.0,
        )
        reader.assert_called_once()
        self.assertEqual(reader.call_args.args[0], question)
        self.assertEqual(field["answer_assignment"], {"answer": "PR-318"})

    def test_weak_field_abstains_even_for_what_is(self):
        question = "What is the value mentioned in the document?"
        field, reader = self._run_field(question, lambda _text: 1.0)
        reader.assert_not_called()
        self.assertEqual(field["answer_assignment"], {})
        probe = field["probe_calls"][-1]
        self.assertEqual(probe["reason"], "no_strict_field_dominance")
        self.assertEqual(probe["energy_gap"], 0.0)


if __name__ == "__main__":
    unittest.main()
