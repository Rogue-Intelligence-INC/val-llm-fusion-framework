"""泛选择: option signals (A / 甲 / fuzzy) must answer or supplement the item."""
from __future__ import annotations

import unittest

from valhalla_server.choice_signals import (
    match_option_label_from_text,
    supplement_selection_option_answer,
)
from valhalla_server.evidence import apply_winner_fate_answer
from valhalla_server.sequence_signals import fate_answer_from_winner_signal


class SelectionOptionSignalAnswersTests(unittest.TestCase):
    def test_structural_readout_still_defers_selection_to_apply_winner(self):
        field = {
            "winner_signal_id": "sig_group_opt_a",
            "winner_group_id": "sig_group_opt_a",
            "winner_label": "A",
            "winner_indexes": [0, 1],
            "groups": [{
                "kind": "selection_option",
                "label": "A",
                "signal_id": "sig_group_opt_a",
                "group_id": "sig_group_opt_a",
                "member_indexes": [0, 1],
            }],
        }
        corpus = ["intent not to be bound", "expressed intent controls"]
        readout = fate_answer_from_winner_signal(field, corpus)
        # Structural readout leaves selection emission to apply/integrate supplement.
        self.assertFalse(readout.get("ok"))
        self.assertEqual(readout.get("reason"), "selection_path_only")
        self.assertEqual(readout.get("label"), "A")

    def test_writer_body_without_letter_is_supplemented_to_option_signal(self):
        corpus = [
            "Parties' expressed intent not to be bound until signed.",
            "Agreement on all essential terms of the transaction.",
            "Basic terms of the main agreement were defined in the memo.",
        ]
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "winner_label": "C",
                "judgment_flow_label": "C",
                "judgment_flow_indexes": [2],
                "winner_signal_id": "sig_folded",
                "winner_group_id": "sig_folded",
                "winner_indexes": [0, 1, 2],
                "ranked_indexes": [0, 1, 2],
                "n_groups": 2,
                "set_folded": True,
                "anti_contamination": False,
                "similar_groups": False,
            },
            "energy_field": {
                "winner_label": None,
                "winner_signal_id": "sig_folded",
                "winner_indexes": [0, 1, 2],
                "ranked_indexes": [0, 1, 2],
                "set_folded": True,
                "judgment_flow_indexes": [2],
                "judgment_flow_label": "C",
                "groups": [
                    {
                        "kind": "selection_option",
                        "label": "A",
                        "signal_id": "sig_a",
                        "member_indexes": [0],
                        "strength": 1.0,
                        "fate_total": 1.0,
                    },
                    {
                        "kind": "selection_option",
                        "label": "C",
                        "signal_id": "sig_c",
                        "member_indexes": [2],
                        "strength": 3.0,
                        "fate_total": 9.0,
                    },
                ],
            },
        }
        question = (
            "What do these two cases have in common?\n"
            "A. Intent truthfulness is paramount.\n"
            "C. The basic terms of the main agreement are defined.\n"
        )
        options = {
            "is_choice": True,
            "scheme": "latin",
            "options": ["A", "C"],
            "option_texts": {
                "A": "Intent truthfulness is paramount.",
                "C": "The basic terms of the main agreement are defined.",
            },
        }

        release, answered = apply_winner_fate_answer(
            question, corpus, {"model_thought": "", "steps": []}, multi,
            organized=[{"id": 2, "text": corpus[2]}],
            choice_signals={
                "options": options,
                "option_only": True,
                "llm_probe": {
                    "ok": True,
                    "answer_draft": "The basic terms of the main agreement are defined.",
                    "leading": "C",
                    "signal_only": True,
                },
            },
        )
        self.assertTrue(answered)
        answer = (release.get("answer") or "").strip()
        self.assertTrue(answer.startswith("C"))
        self.assertIn("basic terms", answer.casefold())
        wfa = release.get("winner_fate_answer") or {}
        # Structured field label resolves the option id; content only supplements.
        self.assertEqual(wfa.get("method"), "selection_option_field_rating")
        self.assertTrue(wfa.get("selection_option_supplemented"))
        self.assertEqual(wfa.get("writer_status"), "cancelled")

    def test_winner_option_signal_answers_when_writer_empty(self):
        corpus = ["line about intent", "line about essential terms"]
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "winner_label": "甲",
                "winner_signal_id": "sig_jia",
                "winner_indexes": [0],
                "ranked_indexes": [0, 1],
                "n_groups": 2,
                "anti_contamination": True,
                "similar_groups": False,
            },
            "energy_field": {
                "winner_label": "甲",
                "winner_signal_id": "sig_jia",
                "winner_indexes": [0],
                "ranked_indexes": [0, 1],
                "groups": [{
                    "kind": "selection_option",
                    "label": "甲",
                    "signal_id": "sig_jia",
                    "member_indexes": [0],
                }],
            },
        }
        options = {
            "is_choice": True,
            "scheme": "stem",
            "options": ["甲", "乙"],
            "option_texts": {
                "甲": "expressed intent controls formation",
                "乙": "basic terms alone decide",
            },
        }

        release, answered = apply_winner_fate_answer(
            "选哪一项？\n甲. expressed intent controls formation\n乙. basic terms alone decide",
            corpus,
            {},
            multi,
            organized=[],
            choice_signals={"options": options, "option_only": True, "llm_probe": {"ok": True}},
        )
        self.assertTrue(answered)
        self.assertTrue((release.get("answer") or "").startswith("甲"))
        self.assertIn("intent", (release.get("answer") or "").casefold())

    def test_llm_process_signals_do_not_override_writer(self):
        """LLM process scores are signals only — Writer/content path is not locked."""
        corpus = [
            "Struck brief challenged sex discrimination by the nation and the law.",
            "Ginsburg does not support providing maternity leave to women alone.",
        ]
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "winner_label": "B",
                "judgment_flow_label": "B",
                "judgment_flow_indexes": [0],
                "winner_signal_id": "sig_folded",
                "winner_indexes": [0, 1],
                "ranked_indexes": [0, 1],
                "n_groups": 2,
                "set_folded": True,
                "anti_contamination": False,
            },
            "energy_field": {
                "winner_signal_id": "sig_folded",
                "winner_indexes": [0, 1],
                "ranked_indexes": [0, 1],
                "set_folded": True,
                "judgment_flow_indexes": [0],
                "judgment_flow_label": "B",
                "groups": [
                    {
                        "kind": "selection_option",
                        "label": "B",
                        "signal_id": "sig_b",
                        "member_indexes": [0],
                        "strength": 2.0,
                        "fate_total": 9.0,
                    },
                    {
                        "kind": "selection_option",
                        "label": "D",
                        "signal_id": "sig_d",
                        "member_indexes": [1],
                        "strength": 1.0,
                        "fate_total": 1.0,
                    },
                ],
            },
        }
        options = {
            "is_choice": True,
            "scheme": "letter",
            "options": ["A", "B", "C", "D"],
            "option_texts": {
                "B": "Sex discrimination under national law.",
                "D": "Ginsburg does not support providing maternity leave to women alone.",
            },
        }

        release, answered = apply_winner_fate_answer(
            "Q?\nA. a\nB. b\nC. c\nD. d",
            corpus,
            {
                "model_thought": "B",
                "sources": [0],
                "steps": [{"action": "llm_process_signal", "answer": "B", "sources": [0]}],
            },
            multi,
            organized=[{"id": 0, "text": corpus[0]}, {"id": 1, "text": corpus[1]}],
            choice_signals={
                "options": options,
                "llm_strong_reference": None,
                "llm_process_signals": True,
                "llm_probe": {
                    "ok": True,
                    "leading": "D",
                    "answer_draft": "B",
                    "option_scores": {"D": 0.9, "B": 0.2},
                    "signal_only": True,
                },
            },
        )
        self.assertTrue(answered)
        wfa = release.get("winner_fate_answer") or {}
        self.assertNotEqual(wfa.get("method"), "llm_judgment_strong_reference")
        self.assertTrue((release.get("answer") or "").upper().startswith("B"))

    def test_judgment_rejects_stream_swap_keeps_prior_flow(self):
        """Prior Ginsburg flow cannot be replaced by China-stream Writer cites."""
        corpus = [
            "Ginsburg Struck brief on sex discrimination under national law.",
            "China Ethical Principles and egg freezing ban for unmarried women.",
        ]
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "winner_label": None,
                "judgment_flow_label": "B",
                "judgment_flow_indexes": [0],
                "winner_signal_id": "sig_folded",
                "winner_indexes": [0, 1],
                "ranked_indexes": [0, 1],
                "n_groups": 2,
                "set_folded": True,
                "anti_contamination": False,
            },
            "energy_field": {
                "winner_signal_id": "sig_folded",
                "winner_indexes": [0, 1],
                "ranked_indexes": [0, 1],
                "set_folded": True,
                "judgment_flow_indexes": [0],
                "judgment_flow_label": "B",
                "groups": [
                    {
                        "kind": "selection_option",
                        "label": "B",
                        "signal_id": "sig_b",
                        "member_indexes": [0],
                        "strength": 5.0,
                        "fate_total": 20.0,
                    },
                    {
                        "kind": "selection_option",
                        "label": "C",
                        "signal_id": "sig_c",
                        "member_indexes": [1],
                        "strength": 5.0,
                        "fate_total": 2.0,
                    },
                ],
            },
        }
        options = {
            "is_choice": True,
            "scheme": "letter",
            "options": ["B", "C"],
            "option_texts": {
                "B": "Sex discrimination under national law.",
                "C": "Legal moral factors led China to ban egg freezing.",
            },
        }

        # Off-flow LLM draft is ignored when prior flow thought already locks B.
        release, answered = apply_winner_fate_answer(
            "Q?\nB. b\nC. c",
            corpus,
            {
                "model_thought": "B",
                "sources": [0],
                "steps": [{"action": "llm_process_signal", "answer": "B", "sources": [0]}],
            },
            multi,
            organized=[{"id": 0, "text": corpus[0]}, {"id": 1, "text": corpus[1]}],
            choice_signals={
                "options": options,
                "option_only": True,
                "llm_probe": {
                    "ok": True,
                    "answer_draft": "B",
                    "leading": "B",
                    "signal_only": True,
                },
            },
        )
        self.assertTrue(answered)
        self.assertEqual(release.get("model_thought"), "B")
        self.assertTrue((release.get("answer") or "").upper().startswith("B"))
        self.assertNotIn(1, release.get("sources") or [])

    def test_match_option_label_from_prose(self):
        options = {
            "options": ["A", "C"],
            "option_texts": {
                "A": "Intent truthfulness is paramount.",
                "C": "The basic terms of the main agreement are defined.",
            },
        }
        self.assertEqual(
            match_option_label_from_text(
                "The basic terms of the main agreement are defined.", options,
            ),
            "C",
        )
        text, reason = supplement_selection_option_answer(
            answer="The basic terms of the main agreement are defined.",
            options=options,
        )
        self.assertTrue(text.startswith("C"))
        self.assertEqual(reason, "selection_option_content_match")


if __name__ == "__main__":
    unittest.main()
