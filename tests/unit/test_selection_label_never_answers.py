"""Invariant: option winner_label is path identity — never the official answer."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from valhalla_server.evidence import apply_winner_fate_answer
from valhalla_server.sequence_signals import fate_answer_from_winner_signal


class SelectionLabelNeverAnswersTests(unittest.TestCase):
    def test_fate_readout_does_not_emit_option_letter(self):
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
        self.assertFalse(readout.get("ok"))
        self.assertEqual(readout.get("reason"), "selection_path_only")
        self.assertFalse(readout.get("answers", True))
        self.assertFalse((readout.get("answer") or "").strip())
        self.assertEqual(readout.get("label"), "A")

    def test_apply_winner_never_locks_label_as_answer(self):
        corpus = [
            "Parties' expressed intent not to be bound until signed.",
            "Agreement on all essential terms of the transaction.",
            "Basic terms of the main agreement were defined in the memo.",
        ]
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "winner_label": "A",
                "winner_signal_id": "sig_group_opt_a",
                "winner_group_id": "sig_group_opt_a",
                "winner_indexes": [0],
                "ranked_indexes": [0, 1, 2],
                "n_groups": 2,
                "anti_contamination": True,
                "similar_groups": False,
            },
            "energy_field": {
                "winner_label": "A",
                "winner_signal_id": "sig_group_opt_a",
                "winner_indexes": [0],
                "ranked_indexes": [0, 1, 2],
                "groups": [{
                    "kind": "selection_option",
                    "label": "A",
                    "signal_id": "sig_group_opt_a",
                    "group_id": "sig_group_opt_a",
                    "member_indexes": [0],
                }],
            },
        }
        question = (
            "What do these two cases have in common?\n"
            "A. Intent truthfulness is paramount.\n"
            "C. The basic terms of the main agreement are defined.\n"
        )

        def fake_writer(question_text, primary, pool, preserve_order=False):
            del question_text, primary, preserve_order
            # Even if Writer wrongly echoes A, Valhalla must not claim label lock.
            return {
                "decision": "complete",
                "answer": "C. The basic terms of the main agreement are defined.",
                "sources": [item.get("id") for item in pool if isinstance(item, dict)],
            }

        with patch("valhalla_server.evidence.local_answer", side_effect=fake_writer):
            release, answered = apply_winner_fate_answer(
                question, corpus, {"model_thought": "A", "steps": []}, multi,
                organized=[{"id": 0, "text": corpus[0]}, {"id": 1, "text": corpus[1]}],
            )
        self.assertTrue(answered)
        wfa = release.get("winner_fate_answer") or {}
        self.assertFalse(wfa.get("path_hint_used"))
        self.assertFalse(wfa.get("label_locked"))
        self.assertEqual(wfa.get("method"), "writer_on_winner_path")
        self.assertNotEqual((release.get("answer") or "").strip(), "A")
        self.assertIn("basic terms", (release.get("answer") or "").casefold())

    def test_apply_winner_ignores_legacy_selection_readout_ok(self):
        """Even if readout regresses to ok+label, selection_field still forbids lock."""
        corpus = ["line about intent", "line about essential terms"]
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "winner_label": "A",
                "winner_signal_id": "sig_a",
                "winner_indexes": [0],
                "ranked_indexes": [0, 1],
                "n_groups": 2,
                "anti_contamination": True,
            },
            "energy_field": {
                "winner_label": "A",
                "winner_signal_id": "sig_a",
                "winner_indexes": [0],
                "ranked_indexes": [0, 1],
                "groups": [{
                    "kind": "selection_option",
                    "label": "A",
                    "signal_id": "sig_a",
                    "member_indexes": [0],
                }],
            },
        }

        def fake_writer(*_a, **_k):
            return {"decision": "complete", "answer": "C", "sources": [0]}

        with patch(
            "valhalla_server.evidence.fate_answer_from_winner_signal",
            return_value={
                "ok": True,
                "answer": "A",
                "method": "selection_option_readout",
                "sources": [0],
            },
        ), patch("valhalla_server.evidence.local_answer", side_effect=fake_writer):
            release, answered = apply_winner_fate_answer(
                "Pick A or C", corpus, {}, multi, organized=[],
            )
        self.assertTrue(answered)
        self.assertFalse((release.get("winner_fate_answer") or {}).get("path_hint_used"))
        self.assertEqual(release.get("answer"), "C")

    def test_llm_probe_strong_reference_overrides_writer_flip(self):
        corpus = [
            "Struck brief challenged sex discrimination by the nation and the law.",
            "Ginsburg does not support providing maternity leave to women alone.",
        ]
        multi = {
            "field_adjudication": {
                "kind": "selection_option_field",
                "winner_label": None,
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
                "groups": [
                    {"kind": "selection_option", "label": "B", "signal_id": "sig_b", "member_indexes": [0]},
                    {"kind": "selection_option", "label": "D", "signal_id": "sig_d", "member_indexes": [1]},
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

        def fake_writer(*_a, **_k):
            return {"decision": "complete", "answer": "B", "sources": [0]}

        with patch("valhalla_server.evidence.local_answer", side_effect=fake_writer):
            release, answered = apply_winner_fate_answer(
                "Q?\nA. a\nB. b\nC. c\nD. d",
                corpus,
                {"model_thought": "B"},
                multi,
                organized=[{"id": 0, "text": corpus[0]}, {"id": 1, "text": corpus[1]}],
                choice_signals={
                    "options": options,
                    "llm_strong_reference": "D",
                    "llm_probe": {"ok": True, "leading": "D", "option_scores": {"D": 0.9, "B": 0.2}},
                },
            )
        self.assertTrue(answered)
        wfa = release.get("winner_fate_answer") or {}
        self.assertEqual(wfa.get("method"), "llm_judgment_strong_reference")
        self.assertFalse(wfa.get("label_locked"))
        self.assertIn("maternity", (release.get("answer") or "").casefold())


if __name__ == "__main__":
    unittest.main()
