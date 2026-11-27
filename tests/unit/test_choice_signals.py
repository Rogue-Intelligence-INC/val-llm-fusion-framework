"""Unit tests for generalized choice recognition and joint signal strength."""

from __future__ import annotations

import os
import unittest

from valhalla_server import choice_signals as cs


class InferChoiceOptionsTests(unittest.TestCase):
    def test_latin_marked_options(self):
        question = (
            "Which city is the capital?\n"
            "A. Paris\n"
            "B. London\n"
            "C. Berlin\n"
            "D. Madrid\n"
        )
        result = cs.infer_choice_options(question)
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["scheme"], "latin")
        self.assertEqual(result["options"], ["A", "B", "C", "D"])
        self.assertEqual(result["option_texts"]["B"], "London")

    def test_numbered_options(self):
        question = "Select one:\n1. Red\n2. Green\n3. Blue"
        result = cs.infer_choice_options(question)
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["options"], ["1", "2", "3"])
        self.assertEqual(result["option_texts"]["2"], "Green")

    def test_roman_options(self):
        question = "Pick a clause:\nI. First clause\nII. Second clause\nIII. Third clause"
        result = cs.infer_choice_options(question)
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["scheme"], "roman")
        self.assertEqual(result["options"], ["I", "II", "III"])

    def test_yes_no(self):
        result = cs.infer_choice_options("Answer yes or no. Did the treaty take effect in 1919?")
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["scheme"], "binary")
        self.assertEqual(result["options"], ["yes", "no"])

    def test_true_false(self):
        result = cs.infer_choice_options("True or false: water boils at 100C at sea level.")
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["options"], ["true", "false"])

    def test_stems(self):
        question = "选择正确答案：\n甲、北京\n乙、上海\n丙、广州\n丁、深圳"
        result = cs.infer_choice_options(question)
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["scheme"], "stem")
        self.assertEqual(result["options"], ["甲", "乙", "丙", "丁"])

    def test_iroha(self):
        question = "次のうち正しいものはどれか。\nイ. 東京\nロ. 大阪\nハ. 名古屋"
        result = cs.infer_choice_options(question)
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["scheme"], "iroha")
        self.assertEqual(result["options"], ["イ", "ロ", "ハ"])

    def test_option_word_numbers(self):
        question = "Pick one. option 1: apple; option 2: pear; option 3: plum"
        result = cs.infer_choice_options(question)
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["options"], ["1", "2", "3"])
        self.assertIn("apple", result["option_texts"]["1"])

    def test_letter_list_instruction_without_bodies(self):
        question = "Answer the multiple-choice question. Reply with a single letter A, B, C, or D."
        result = cs.infer_choice_options(question)
        self.assertTrue(result["is_choice"])
        self.assertEqual(result["options"], ["A", "B", "C", "D"])

    def test_open_ended_is_not_a_choice(self):
        question = "A procedure used in 1919 assigned a postal code to Lyon. What was the code?"
        result = cs.infer_choice_options(question)
        self.assertFalse(result["is_choice"])
        self.assertEqual(result["options"], [])

    def test_evidence_fills_bodies_when_question_lists_labels(self):
        question = "Which option is correct? Choose A, B, C, or D."
        corpus = [
            "A. The river froze in January.",
            "B. The river froze in March.",
            "C. The river did not freeze.",
            "D. The account is silent.",
        ]
        result = cs.infer_choice_options(question, corpus)
        self.assertEqual(result["options"], ["A", "B", "C", "D"])
        self.assertEqual(result["option_texts"]["B"], "The river froze in March.")

    def test_not_keyed_off_correct_answer_phrase(self):
        # The phrase alone, with no option set, is not enough.
        result = cs.infer_choice_options("The correct answer is (X). What year was the treaty signed?")
        self.assertFalse(result["is_choice"])
        self.assertEqual(result["options"], [])


class JointSignalTests(unittest.TestCase):
    def test_blend_requires_both_sides_to_be_joint(self):
        joint, source = cs.blend_joint_scores(0.8, 0.6)
        self.assertEqual(source, "llm_and_boost")
        self.assertGreater(joint, 0.6)
        joint, source = cs.blend_joint_scores(0.8, None)
        self.assertEqual(source, "boost_only_llm_unavailable")
        self.assertEqual(joint, 0.8)
        joint, source = cs.blend_joint_scores(None, 0.9)
        self.assertEqual(source, "llm_only_boost_unavailable")

    def test_leading_option_from_thought_is_scheme_agnostic(self):
        roman = {"options": ["I", "II", "III"], "scheme": "roman"}
        self.assertEqual(cs.leading_option_from_text("The correct answer is II.", roman), "II")
        stems = {"options": ["甲", "乙", "丙"], "scheme": "stem"}
        self.assertEqual(cs.leading_option_from_text("答案是乙。", stems), "乙")
        yes_no = {"options": ["yes", "no"], "scheme": "binary"}
        self.assertEqual(cs.leading_option_from_text("The answer is yes.", yes_no), "yes")

    def test_parse_probe_accepts_non_latin_labels(self):
        raw = '{"is_choice": true, "options": ["甲", "乙", "丙"], "scores": {"甲": 0.1, "乙": 0.8, "丙": 0.2}, "leading": "乙", "line_scores": {"2": 0.9}, "supporting_line_ids": [2]}'
        parsed = cs.parse_llm_probe(raw)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["leading"], "乙")
        self.assertEqual(parsed["option_scores"]["乙"], 0.8)
        self.assertEqual(parsed["line_scores"][2], 0.9)

    def test_conflict_when_thought_disagrees_with_strong_joint_leader(self):
        options = {"options": ["1", "2", "3"], "scheme": "number"}
        boost = {
            "1": {"boost": 0.1, "evidence_indexes": []},
            "2": {"boost": 0.8, "evidence_indexes": [4]},
            "3": {"boost": 0.2, "evidence_indexes": []},
        }
        pack = cs.combine_option_signals(options, boost, {"1": 0.1, "2": 0.9, "3": 0.1}, thought_leading="1")
        self.assertEqual(pack["leading"], "2")
        self.assertTrue(pack["conflict"])
        self.assertEqual(cs.choice_conflict_reason(pack), "choice_option_signal_conflict")

    def test_no_conflict_when_thought_matches_leader(self):
        options = {"options": ["A", "B"], "scheme": "latin"}
        boost = {"A": {"boost": 0.7, "evidence_indexes": [0]}, "B": {"boost": 0.2, "evidence_indexes": []}}
        pack = cs.combine_option_signals(options, boost, {"A": 0.8, "B": 0.1}, thought_leading="A")
        self.assertFalse(pack["conflict"])
        self.assertIsNone(cs.choice_conflict_reason(pack))

    def test_strengthen_indexes_are_thresholded_and_capped(self):
        lines = [{"index": i, "joint": score} for i, score in enumerate([0.1, 0.9, 0.4, 0.34, 0.7])]
        indexes = cs.strong_capture_indexes(lines, threshold=0.35, cap=2)
        self.assertEqual(indexes, [1, 2])

    def test_flag_is_off_by_default(self):
        os.environ.pop(cs.JOINT_STRENGTHEN_ENV, None)
        self.assertFalse(cs.joint_signal_strengthen_enabled())
        os.environ[cs.JOINT_STRENGTHEN_ENV] = "1"
        self.assertTrue(cs.joint_signal_strengthen_enabled())
        os.environ[cs.JOINT_STRENGTHEN_ENV] = "0"
        self.assertFalse(cs.joint_signal_strengthen_enabled())
        os.environ.pop(cs.JOINT_STRENGTHEN_ENV, None)

    def test_collect_records_joint_flag_and_does_not_emit(self):
        os.environ[cs.JOINT_STRENGTHEN_ENV] = "1"
        try:
            question = "True or false: the code is 42."
            corpus = ["The special magic number is 42.", "Unrelated weather notes."]
            collected = cs.collect_official_signals(question=question, corpus=corpus)
            self.assertTrue(collected["is_choice"])
            self.assertEqual(collected["options"]["options"], ["true", "false"])
            self.assertTrue(collected["joint_signal_strengthen"])
            self.assertTrue(collected["strengthen_indexes"])
            # Capture indexes exist for a later verify include; nothing here emits.
            self.assertNotIn("answer", collected)
        finally:
            os.environ.pop(cs.JOINT_STRENGTHEN_ENV, None)

    def test_looks_like_selection_question(self):
        self.assertTrue(cs.looks_like_selection_question("Which of the following is correct? A. 1 B. 2"))
        self.assertFalse(cs.looks_like_selection_question("What year was the treaty signed?"))



class OfficialDecisionGateTests(unittest.TestCase):
    def _signals(self, **overrides):
        payload = {
            "is_choice": True,
            "options": {"is_choice": True, "scheme": "binary", "options": ["yes", "no"], "option_texts": {}, "source": "question"},
            "option_signals": {"leading": "yes", "conflict": False, "signals": {}},
            "line_signals": [{"index": 0, "boost": 0.8, "llm": 0.9, "joint": 0.9, "source": "llm_and_boost"}],
            "llm_probe": {"ok": True, "is_choice": True, "leading": "yes", "options": ["yes", "no"]},
            "strengthen_indexes": [0],
            "joint_signal_strengthen": True,
            "conflict_reason": None,
        }
        payload.update(overrides)
        return payload

    def test_unverified_stays_abstain_even_with_strong_joint(self):
        from valhalla_server.fate_coverage import decide_official_output
        out = decide_official_output(
            "Answer yes or no. Is the code 42?",
            ["The special magic number is 42."],
            {"decision": "abstain", "reason": "one_or_more_facets_unverified"},
            {},
            {"decision": "answer", "answer": "yes", "sources": [0], "model_thought": "yes"},
            require_complete_verification=True,
            choice_signals=self._signals(),
        )
        self.assertEqual(out["decision"], "abstain")
        self.assertEqual(out["reason"], "one_or_more_facets_unverified")
        self.assertEqual(out["answer"], "")
        self.assertIn("joint_signal_strength", out)
        self.assertTrue(out["joint_signal_strength"]["joint_signal_strengthen"])

    def test_conflict_abstains_only_after_verification_passes(self):
        from valhalla_server.fate_coverage import decide_official_output
        signals = self._signals(
            conflict_reason="choice_option_signal_conflict",
            option_signals={"leading": "no", "thought_leading": "yes", "conflict": True, "signals": {}},
        )
        out = decide_official_output(
            "Answer yes or no. Is the code 42?",
            ["The special magic number is 42."],
            {"decision": "answer", "reason": "all_facets_fate_verified", "sources": [0]},
            {},
            {"decision": "answer", "answer": "yes", "sources": [0], "model_thought": "yes"},
            require_complete_verification=True,
            choice_signals=signals,
        )
        self.assertEqual(out["decision"], "abstain")
        self.assertEqual(out["reason"], "choice_option_signal_conflict")
        self.assertEqual(out["answer"], "")
        self.assertEqual(out["choice_signals"]["options"], ["yes", "no"])


if __name__ == "__main__":
    unittest.main()
