import unittest

from valhalla_server.multi_strength import compare_multi_strength, integrate_official_answer
from valhalla_server.sequence_signals import (
    build_signal_groups,
    detect_sequence_structure,
    fate_answer_from_winner_signal,
    field_group_signal_id,
    integrated_energy_field,
    line_signal_id,
    materialize_signals_with_physics,
    readout_assign_chain,
    readout_numbered_block,
    sequence_energy,
    sequence_include_indexes,
    sources_on_winner_signal,
    sources_only_on_non_winner,
)


class SequenceSignalsTests(unittest.TestCase):
    def test_numbered_ids_from_corpus_shape_only(self):
        numbered = " ".join(f"{i}. item{i}" for i in range(1, 12))
        corpus = [
            "Answer: ignore this shape cue in detection",
            numbered,
            "noise line without ids",
        ]
        structure = detect_sequence_structure("any question text", corpus)
        self.assertTrue(structure["is_sequence"])
        self.assertEqual(structure["kind"], "numbered_ids")
        self.assertEqual(structure["member_indexes"], [1])

    def test_assign_ids_need_multiple_members(self):
        corpus = [
            "VAR ALPHA = one",
            "Answer: VAR LEAK = noise",
            "VAR BETA = two",
            "GAMMA = three",
        ]
        structure = detect_sequence_structure("unrelated topic", corpus)
        self.assertTrue(structure["is_sequence"])
        self.assertEqual(structure["kind"], "assign_ids")
        self.assertEqual(structure["member_indexes"], [0, 1, 2, 3])

    def test_sequence_energy_native_fallback_without_corpus(self):
        members = [0, 1, 2]
        energy = sequence_energy(members, {0: 0.2, 1: 1.5, 2: 0.9})
        self.assertEqual(energy["leader_index"], 1)
        self.assertEqual(energy["ranked_indexes"], [1, 2, 0])

    def test_group_uses_standard_sig_group_id(self):
        heavy = " ".join(f"{i}. word{i}" for i in range(1, 80))
        corpus = ["preamble", heavy]
        structure = detect_sequence_structure("q", corpus)
        groups = build_signal_groups(structure, corpus)
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]["signal_id"].startswith("sig_group_"))
        self.assertEqual(groups[0]["signal_id"], field_group_signal_id([1], corpus))

    def test_structure_split_immediately_gets_fate_physics(self):
        heavy = " ".join(f"{i}. word{i}" for i in range(1, 80))
        corpus = ["preamble", heavy]
        structure = detect_sequence_structure("q", corpus)
        physics = materialize_signals_with_physics(corpus, {1: 3.0}, structure)
        self.assertEqual(physics["n_signals"], 2)
        self.assertTrue(all(row["signal_id"].startswith("sig_") for row in physics["lines"]))
        self.assertEqual(physics["lines"][1]["strength"], 3.0)
        self.assertGreaterEqual(physics["n_groups"], 1)
        self.assertTrue(physics["groups"][0]["signal_id"].startswith("sig_group_"))
        self.assertEqual(line_signal_id(heavy), physics["lines"][1]["signal_id"])

    def test_numbered_groups_prefer_heavy_list_over_answer_leak(self):
        """Organization scale ⊕ probe: heavy list beats short high-probe leak."""
        leak = (
            "Question: What are the 10 most common words? Answer: The top 10 words "
            "are: 1. a 2. b 3. c 4. d 5. e 6. f 7. g 8. h 9. i 10. j"
        )
        heavy = " ".join(f"{i}. word{i}" for i in range(1, 80))
        light = " ".join(f"{i}. other{i}" for i in range(1, 20))
        corpus = ["preamble", light, leak, "preamble2", heavy]
        structure = detect_sequence_structure("q", corpus)
        responses = {1: 0.0, 2: 10.0, 4: 0.0}
        field = integrated_energy_field(structure, corpus, responses)
        self.assertEqual(field["winner_indexes"], [4])
        self.assertTrue(field["winner_signal_id"].startswith("sig_group_"))
        self.assertFalse(field["similar_groups"])
        self.assertTrue(sources_on_winner_signal([4], field))
        self.assertTrue(sources_only_on_non_winner([2], field))
        self.assertEqual(sequence_include_indexes(structure, responses, corpus=corpus)[0][0], 4)

    def test_assign_chains_are_separate_signal_groups(self):
        corpus = [
            "noise",
            "VAR TVH = 51090",
            "VAR UMG = VAR TVH",
            "VAR LSG = VAR UMG",
            "pad",
            "VAR KDRXW = 26023",
            "VAR XUFUS = VAR KDRXW",
            "VAR MOXDD = VAR XUFUS",
        ]
        structure = detect_sequence_structure("q", corpus)
        groups = build_signal_groups(structure, corpus)
        member_sets = [tuple(g["member_indexes"]) for g in groups]
        self.assertIn((1, 2, 3), member_sets)
        self.assertIn((5, 6, 7), member_sets)
        self.assertTrue(all(g["signal_id"].startswith("sig_group_") for g in groups))

    def test_var_chain_fate_native_breaks_tie(self):
        """Equal organization: Fate-native activation picks the winning chain."""
        corpus = [
            "noise",
            "VAR TVH = 51090",
            "VAR UMG = VAR TVH",
            "VAR LSG = VAR UMG",
            "pad",
            "VAR KDRXW = 26023",
            "VAR XUFUS = VAR KDRXW",
            "VAR MOXDD = VAR XUFUS",
        ]
        structure = detect_sequence_structure("q", corpus)
        responses = {1: 0.0, 2: 0.0, 3: 0.0, 5: 2.0, 6: 2.0, 7: 2.0}
        field = integrated_energy_field(structure, corpus, responses)
        self.assertFalse(field["similar_groups"])
        self.assertEqual(field["winner_indexes"], [5, 6, 7])
        readout = fate_answer_from_winner_signal(field, corpus)
        self.assertTrue(readout["ok"])
        self.assertEqual(readout["answer"], "KDRXW XUFUS MOXDD")

    def test_fate_layer_correction_breaks_flat_similarity(self):
        corpus = [
            "VAR A = 1",
            "VAR B = VAR A",
            "VAR C = VAR B",
            "VAR X = 9",
            "VAR Y = VAR X",
            "VAR Z = VAR Y",
        ]
        structure = detect_sequence_structure("q", corpus)
        responses = {0: 2.0, 1: 2.0, 2: 2.0, 3: 0.0, 4: 0.0, 5: 0.0}
        field = integrated_energy_field(structure, corpus, responses)
        self.assertFalse(field["similar_groups"])
        self.assertEqual(field["winner_indexes"], [0, 1, 2])

    def test_numbered_frequency_readout(self):
        words = (
            "1. apple 2. banana 3. apple 4. cherry 5. banana 6. apple "
            "7. date 8. elder 9. fig 10. grape 11. honey 12. ice"
        )
        corpus = ["What are the 3 most common words?", words]
        structure = detect_sequence_structure("q", corpus)
        field = integrated_energy_field(structure, corpus, {})
        self.assertEqual(field["winner_indexes"], [1])
        readout = fate_answer_from_winner_signal(field, corpus)
        self.assertTrue(readout["ok"])
        self.assertEqual(readout["answer"], "apple banana cherry")
        self.assertEqual(
            readout_numbered_block(words, corpus, 1)["items"][:3],
            ["apple", "banana", "cherry"],
        )
        self.assertEqual(readout_assign_chain([1, 2], ["x", "VAR A = 1", "VAR B = VAR A"])["answer"], "A B")

    def test_winner_priority_rejects_non_winner_signal_sources(self):
        leak = (
            "Question: What are the 10 most common words? Answer: The top 10 words "
            "are: 1. a 2. b 3. c 4. d 5. e 6. f 7. g 8. h 9. i 10. j"
        )
        heavy = " ".join(f"{i}. word{i}" for i in range(1, 80))
        light = " ".join(f"{i}. other{i}" for i in range(1, 20))
        corpus = ["preamble", light, leak, "preamble2", heavy]
        comparison = compare_multi_strength("q", corpus, responses={2: 10.0})
        self.assertEqual(comparison["field_adjudication"]["winner_indexes"], [4])
        thought = "The top 10 words are: 1. a 2. b 3. c 4. d 5. e 6. f 7. g 8. h 9. i 10. j"
        out = integrate_official_answer(
            "q", corpus,
            {"decision": "answer", "sources": [4]},
            {},
            {"decision": "answer", "answer": thought, "sources": [2], "model_thought": thought},
            multi_strength=comparison,
        )
        self.assertEqual(out["decision"], "abstain")
        self.assertEqual(out["reason"], "winner_priority_await_winner_answer")
        self.assertEqual(out["sources"], [4])

    def test_winner_signal_stamped_release_emits(self):
        heavy = " ".join(f"{i}. word{i}" for i in range(1, 80))
        light = " ".join(f"{i}. other{i}" for i in range(1, 20))
        corpus = ["preamble", light, "noise", "preamble2", heavy]
        comparison = compare_multi_strength("q", corpus, responses={})
        winner_sid = comparison["field_adjudication"]["winner_signal_id"]
        answer = "word1 word2 word3"
        out = integrate_official_answer(
            "q", corpus,
            {"decision": "answer", "sources": [4]},
            {},
            {
                "decision": "answer",
                "answer": answer,
                "sources": [4],
                "model_thought": answer,
                "winner_signal_id": winner_sid,
                "winner_fate_answer": {"status": "answered", "signal_id": winner_sid},
            },
            multi_strength=comparison,
        )
        self.assertEqual(out["decision"], "answer")
        self.assertEqual(out["sources"][0], 4)
        self.assertEqual(out.get("winner_signal_id"), winner_sid)


if __name__ == "__main__":
    unittest.main()
