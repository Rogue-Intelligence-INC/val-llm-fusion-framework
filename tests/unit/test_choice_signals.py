"""Unit tests for generalized choice recognition and joint signal strength."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from valhalla_server import choice_signals as cs


class InferChoiceOptionsTests(unittest.TestCase):
    def test_plain_list_likert_without_letters(self):
        question = (
            "How satisfied are you with the product overall?\n"
            "Very satisfied\n"
            "Satisfied\n"
            "Neither satisfied nor dissatisfied\n"
            "Dissatisfied\n"
            "Very dissatisfied"
        )
        opts = cs.infer_choice_options(question, None)
        self.assertTrue(opts["is_choice"])
        self.assertEqual(opts["scheme"], "plain_list")
        self.assertIn("Very satisfied", opts["options"])
        self.assertIn("Very dissatisfied", opts["options"])
        self.assertGreaterEqual(len(opts["options"]), 4)

    def test_inline_enum_parenthetical_and_chinese_chat(self):
        en = cs.infer_choice_options(
            "What is your preferred method of communication? (Phone, Email, Chat, In-person)",
            None,
        )
        self.assertTrue(en["is_choice"])
        self.assertEqual(en["scheme"], "inline_enum")
        self.assertEqual(en["options"][:4], ["Phone", "Email", "Chat", "In-person"])
        zh = cs.infer_choice_options(
            "帮我选一个适合新手的方案：便宜云主机、本地Docker、托管Serverless，还是先别上线？",
            None,
        )
        self.assertTrue(zh["is_choice"])
        self.assertEqual(zh["scheme"], "inline_enum")
        self.assertIn("便宜云主机", zh["options"])
        self.assertIn("先别上线", zh["options"])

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

    def test_question_option_bodies_not_overwritten_by_longer_evidence(self):
        question = (
            "What information can be drawn from the two documents?\n"
            "A. Discrimination against women can be seen in the Ethical Principles alone.\n"
            "B. Ginsberg believes that women are discriminated against by the nation and the law.\n"
            "C. Legal, moral and ethical factors have led to China not allowing women to freeze eggs.\n"
            "D. Ginsburg does not support providing maternity leave to women alone"
        )
        corpus = [
            "A. The familiar demand for equal treatment: In the Struck brief, Ginsburg argued "
            "that mandatory discharge from the military for mothers-to-be enforced a double standard.",
            "B. The anti-stereotyping principle: Ginsburg’s equal protection argument objected "
            "to different treatment and traditional stereotypical sex roles.",
            "C. The anti-subordination principle: The Struck brief characterized the harm of "
            "government-imposed sex roles in the language of subordination at length.",
            "D. Ginsburg does not support providing maternity leave to women alone.",
        ]
        result = cs.infer_choice_options(question, corpus)
        self.assertEqual(result["options"], ["A", "B", "C", "D"])
        self.assertIn("Ethical Principles", result["option_texts"]["A"])
        self.assertNotIn("Struck brief", result["option_texts"]["A"])
        self.assertIn("maternity leave", result["option_texts"]["D"])

    def test_not_keyed_off_correct_answer_phrase(self):
        # The phrase alone, with no option set, is not enough.
        result = cs.infer_choice_options("The correct answer is (X). What year was the treaty signed?")
        self.assertFalse(result["is_choice"])
        self.assertEqual(result["options"], [])

    def test_selection_builds_option_signal_groups(self):
        question = (
            "Which city is the capital?\n"
            "A. Paris\n"
            "B. London\n"
            "C. Berlin\n"
        )
        corpus = [
            "The capital of France is Paris. Paris is the capital city.",
            "London is a major UK city.",
            "Berlin is in Germany.",
        ]
        collected = cs.collect_official_signals(
            question=question,
            corpus=corpus,
            thought="A",
            option_fate_scores={"A": 2.4, "B": 0.2, "C": 0.3},
            llm_probe={
                "ok": True,
                "is_choice": True,
                "options": ["A", "B", "C"],
                "option_scores": {"A": 0.9, "B": 0.1, "C": 0.1},
                "leading": "A",
                "line_scores": {0: 0.9},
                "supporting_line_ids": [0],
            },
        )
        self.assertTrue(collected["is_choice"])
        self.assertTrue(collected.get("option_only"))
        groups = collected.get("option_groups") or []
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(g["kind"] == "selection_option" for g in groups))
        self.assertTrue(all(str(g["signal_id"]).startswith("sig_group_") for g in groups))
        labels = {g["label"] for g in groups}
        self.assertEqual(labels, {"A", "B", "C"})
        field = collected.get("selection_field") or {}
        self.assertEqual(field.get("n_groups"), 3)
        # Single module → fold set into one path signal (放行); no thesis letter.
        self.assertEqual(field.get("adjudication_mode"), "multi_strong_set")
        self.assertIsNone(field.get("winner_label"))
        self.assertTrue(field.get("set_folded"))
        self.assertTrue(field.get("winner_indexes"))
        self.assertIn(0, field.get("ranked_indexes") or [])
        self.assertFalse(field.get("similar_groups"))
        self.assertTrue(field.get("option_only"))
        # LLM process emits scores into option_signals; no judgment lock.
        self.assertIsNone(collected.get("llm_strong_reference"))
        self.assertTrue(collected.get("llm_process_signals"))
        opt_sigs = (collected.get("option_signals") or {}).get("signals") or {}
        self.assertEqual((opt_sigs.get("A") or {}).get("llm"), 0.9)
        by_label = {g["label"]: g for g in groups}
        self.assertEqual(by_label["A"]["fate_native"], 2.4)
        self.assertEqual(by_label["A"]["member_indexes"], [0])

    def test_selection_uses_fate_native_not_thought_probe(self):
        """Identified options: Fate-native scores only — no thought/probe/lexical mass."""
        question = (
            "Which city is the capital?\n"
            "A. Paris\n"
            "B. London\n"
            "C. Berlin\n"
        )
        corpus = [
            "The capital of France is Paris. Paris is the capital city.",
            "London is a major UK city.",
            "Berlin is in Germany.",
        ]
        collected = cs.collect_official_signals(
            question=question,
            corpus=corpus,
            thought="B",
            option_fate_scores={"A": 3.0, "B": 0.2, "C": 0.1},
            llm_probe={
                "ok": True,
                "is_choice": True,
                "options": ["A", "B", "C"],
                "option_scores": {"A": 0.05, "B": 0.95, "C": 0.05},
                "leading": "B",
                "line_scores": {1: 0.9},
                "supporting_line_ids": [1],
            },
        )
        field = collected.get("selection_field") or {}
        # Adaptive: no weak-link → no label lock from Fate-native rank alone.
        self.assertEqual(field.get("adjudication_mode"), "multi_strong_set")
        self.assertIsNone(field.get("winner_label"))
        self.assertIsNone(collected.get("conflict_reason"))
        self.assertEqual(collected.get("strengthen_indexes"), [])
        for group in collected.get("option_groups") or []:
            self.assertNotIn("llm", group)
            self.assertNotIn("joint", group)
            self.assertNotIn("exclusive_hits", group)
            self.assertNotIn("boost", group)
            self.assertIn("fate_native", group)

    def test_selection_without_fate_scores_does_not_invent_winner(self):
        question = "Pick one:\nA. Red\nB. Blue\n"
        collected = cs.collect_official_signals(
            question=question, corpus=["unrelated"], option_fate_scores={},
        )
        field = collected.get("selection_field") or {}
        self.assertTrue(collected.get("option_only"))
        self.assertIsNone(field.get("winner_label"))
        # No Fate scores and no grounded option members → no invented winner.
        self.assertFalse(field.get("decisive"))
        self.assertEqual(field.get("winner_indexes") or [], [])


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
        joint, source = cs.blend_joint_scores(0.8, 0.6, 0.85)
        self.assertEqual(source, "llm_and_boost")
        self.assertGreater(joint, 0.6)

    def test_boost_option_signals_are_grounded_not_empty(self):
        options = {
            "options": ["A", "B"],
            "option_texts": {
                "A": "maternity leave for women alone",
                "B": "sex discrimination under national law",
            },
        }
        corpus = [
            "Ginsburg does not support providing maternity leave for women alone.",
            "unrelated weather notes",
        ]
        equation = {"A": 9.0, "B": 1.0}
        with mock.patch.object(cs, "_fate_connect_scores", return_value={}):
            boost = cs.boost_option_signals(
                "Which?", corpus, options, fate_scores=equation,
            )
        self.assertIsNotNone(boost["A"]["boost"])
        self.assertGreater(boost["A"]["boost"], 0)
        self.assertTrue(boost["A"]["evidence_indexes"])
        self.assertEqual(boost["A"]["source"], "fate_whole_ask_equation")

    def test_satisfied_not_substring_of_dissatisfied(self):
        self.assertEqual(cs.option_signal_similarity("Satisfied", "Dissatisfied with latency"), 0.0)
        self.assertEqual(cs.option_signal_similarity("Satisfied", "user wrote Very satisfied"), 1.0)

    def test_schema_placeholders_are_rejected(self):
        self.assertTrue(cs.is_llm_schema_placeholder("signal draft only"))
        self.assertTrue(cs.is_llm_schema_placeholder("label or short enum id"))
        self.assertTrue(cs.is_llm_schema_placeholder("what the user is asking"))
        self.assertEqual(cs.sanitize_llm_signal_text("signal draft only"), "")
        self.assertEqual(cs.sanitize_llm_signal_text("5479144"), "5479144")
        raw = (
            '{"is_choice": true, "options": ["label or short enum id"], '
            '"scores": {"0-1": 0.8}, "leading": "peak option id or null", '
            '"answer_draft": "signal draft only", "line_scores": {"id": 0.5}, '
            '"supporting_line_ids": []}'
        )
        parsed = cs.parse_llm_probe(raw, {"options": ["A", "B"]})
        self.assertTrue(parsed["ok"])
        self.assertIsNone(parsed["leading"])
        self.assertEqual(parsed["options"], ["A", "B"])
        self.assertEqual(parsed["option_scores"], {})
        self.assertEqual(parsed["line_scores"], {})
        gated = cs.fate_intervene_llm_probe({
            "ok": True,
            "answer_draft": "signal draft only",
            "ask_core": "what the user is asking",
            "leading": "label or short enum id",
            "options": ["A", "B"],
            "option_scores": {"A": 0.9},
        })
        self.assertTrue(gated["fate_intervened"])
        self.assertEqual(gated["answer_draft"], "")
        self.assertIsNone(gated["leading"])
        self.assertIn("forbid_schema_parroting", gated["fate_intervention"]["policy"])

    def test_option_strength_is_whole_ask_equation_not_line_aggregate(self):
        """Strength comes from Fate equation on whole ask; connect only grounds."""
        options = {
            "options": ["Very satisfied", "Dissatisfied"],
            "option_texts": {
                "Very satisfied": "Very satisfied",
                "Dissatisfied": "Dissatisfied",
            },
            "scheme": "plain_list",
        }
        corpus = [
            "NPS follow-up: user wrote Very satisfied and recommended to a colleague.",
            "Ticket note: Dissatisfied with onboarding latency last week.",
        ]
        ask = cs.whole_ask_unit("How satisfied?", corpus)
        self.assertEqual(ask, "How satisfied?")
        # Corpus is signal-fed, never concatenated into the ask unit.
        self.assertNotIn("NPS follow-up", ask)
        equation = {"Very satisfied": 8.0, "Dissatisfied": 3.0}
        with mock.patch.object(cs, "fate_option_native_scores", return_value=equation):
            boost = cs.boost_option_signals("How satisfied?", corpus, options, fate_scores=equation)
        self.assertEqual(boost["Very satisfied"]["boost"], 1.0)
        self.assertLess(boost["Dissatisfied"]["boost"], 1.0)
        self.assertEqual(boost["Very satisfied"]["source"], "fate_whole_ask_equation")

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

    def test_probe_evidence_uses_fate_similarity_without_line_or_char_caps(self):
        """Probe excerpt: all positive-similarity lines, full text — no 12/360 caps."""
        long_body = ("maternity leave for women alone. " * 40).strip()
        options = {
            "options": ["B", "D"],
            "scheme": "latin",
            "option_texts": {
                "B": "sex discrimination by the nation and the law",
                "D": "maternity leave for women alone",
            },
        }
        corpus = [
            "unrelated weather report about rain",
            "Justice argued sex discrimination by the nation and the law in Struck.",
            long_body,
            "another unrelated sports scoreline",
        ]
        # Force unbound Jaccard path (no Fate binding required).
        with mock.patch.object(cs, "_fate_connect_scores", return_value={}):
            rows = cs.probe_evidence_by_fate_similarity(
                "Which claim matches the brief?", options, corpus, responses={2: 3.0},
            )
            messages = cs.build_choice_probe_messages(
                "Which claim matches the brief?", options, corpus, responses={2: 3.0},
            )
        indexes = [row["index"] for row in rows]
        self.assertIn(1, indexes)
        self.assertIn(2, indexes)
        self.assertNotIn(0, indexes)
        self.assertGreaterEqual(len(indexes), 2)
        # Full line text preserved (no 360-char truncate).
        by_index = {row["index"]: row["text"] for row in rows}
        self.assertEqual(by_index[2], long_body)
        self.assertGreater(len(by_index[2]), 360)
        user = json.loads(messages[1]["content"])
        excerpt_ids = [item["id"] for item in user["evidence_lines"]]
        self.assertEqual(set(excerpt_ids), set(indexes))
        excerpt_by_id = {item["id"]: item["text"] for item in user["evidence_lines"]}
        self.assertEqual(excerpt_by_id[2], long_body)

    def test_process_messages_bound_long_signal_feed(self):
        long_body = ("maternity leave for women alone. " * 400).strip()
        options = {
            "options": ["B", "D"],
            "scheme": "latin",
            "option_texts": {"B": "sex discrimination", "D": "maternity leave"},
        }
        with mock.patch.object(cs.prompt_budget, "JUDGE_TOKEN_BUDGET", 4):
            messages = cs.build_answer_set_process_messages(
                "Which claim matches the brief?",
                {"set_kind": "discrete_options", "member_indexes": []},
                options,
                [long_body],
                responses={0: 3.0},
            )
        user = json.loads(messages[1]["content"])
        self.assertTrue(user["fate_signal_feed"])
        text = user["fate_signal_feed"][0]["text"]
        self.assertLessEqual(len(text), cs.prompt_budget.MIN_ITEM_CHARS)
        self.assertIn(cs.prompt_budget.OMISSION_MARKER.strip(), text)
        self.assertLessEqual(len(user["question"]), 4000)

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
            collected = cs.collect_official_signals(
                question=question, corpus=corpus, responses={0: 2.0},
            )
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


class SelectionLlmProcessAndFinalizeTests(unittest.TestCase):
    def _options(self):
        return {
            "is_choice": True,
            "scheme": "latin",
            "options": ["A", "B", "C", "D"],
            "option_texts": {
                "A": "alpha city",
                "B": "bravo town",
                "C": "charlie harbor",
                "D": "delta ridge",
            },
            "source": "question",
        }

    def test_process_selection_locks_option_ids(self):
        options = self._options()
        corpus = ["charlie harbor appears in the brief.", "unrelated weather"]

        class _Done:
            text = json.dumps({
                "is_choice": True,
                "options": ["X", "Y"],
                "scores": {"C": 0.9, "B": 0.2, "X": 0.1},
                "leading": "C",
                "line_scores": {"0": 0.8},
                "supporting_line_ids": [0],
            })
            model = "mock"

        out = cs.process_selection_with_llm(
            "Which place?\nA. alpha city\nB. bravo town\nC. charlie harbor\nD. delta ridge",
            options,
            corpus,
            complete=lambda *a, **k: _Done(),
        )
        self.assertTrue(out["ok"])
        self.assertTrue(out.get("signal_only"))
        self.assertEqual(out["phase"], "llm_process_answer_set_signals")
        self.assertEqual(out["options"], ["A", "B", "C", "D"])
        self.assertEqual(out["leading"], "C")
        self.assertEqual(out["option_scores"].get("C"), 0.9)
        self.assertNotIn("X", out["option_scores"])
        # Process is not a judgment lock.
        self.assertIsNone(cs.llm_judgment_strong_reference(llm_probe=out, options=options))

    def test_finalize_corrects_to_option_id_and_explains(self):
        options = self._options()
        calls = []

        class _Explain:
            text = json.dumps({
                "why_option": "C matches the harbor evidence.",
                "why_answer": "The brief names charlie harbor.",
            })
            model = "mock"

        def complete(*a, **k):
            calls.append(1)
            return _Explain()

        fin = cs.finalize_selection_answer_emit(
            decision="answer",
            answer="charlie harbor",
            question="Which place?",
            options=options,
            corpus=["charlie harbor appears in the brief."],
            winner_indexes=[0],
            llm_ref="A",  # ignored — signal step must not lock
            complete=complete,
        )
        self.assertTrue(fin["corrected"])
        self.assertTrue(fin["explained"])
        self.assertEqual(fin["label"], "C")
        self.assertEqual(fin["reason"], "selection_option_content_match")
        self.assertTrue(fin["answer"].startswith("C. charlie harbor"))
        self.assertIn("Why this option (C):", fin["answer"])
        self.assertIn("Why this answer:", fin["answer"])
        self.assertEqual(len(calls), 1)

    def test_finalize_skips_explain_when_not_answering(self):
        fin = cs.finalize_selection_answer_emit(
            decision="abstain",
            answer="",
            question="Which place?",
            options=self._options(),
            llm_ref="C",
            complete=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no llm")),
        )
        self.assertEqual(fin["reason"], "not_required_to_answer")
        self.assertFalse(fin["corrected"])
        self.assertFalse(fin["explained"])

    def test_selection_explain_prompt_is_context_bounded(self):
        seen = {}

        class _Explain:
            text = json.dumps({"why_option": "C matches.", "why_answer": "The brief names C."})
            model = "mock"

        def complete(messages, **_kwargs):
            seen["messages"] = messages
            return _Explain()

        with mock.patch.object(cs.prompt_budget, "JUDGE_TOKEN_BUDGET", 4):
            result = cs.run_selection_why_explain(
                "Q" * 9000,
                "C",
                self._options(),
                [{"id": 0, "text": "E" * 9000}],
                complete=complete,
            )
        user = json.loads(seen["messages"][1]["content"])
        self.assertTrue(result.startswith("Why this option (C):"))
        self.assertLessEqual(len(user["question"]), 4000)
        self.assertLessEqual(len(user["evidence_lines"][0]["text"]), cs.prompt_budget.MIN_ITEM_CHARS)
        self.assertIn(cs.prompt_budget.OMISSION_MARKER.strip(), user["evidence_lines"][0]["text"])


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

    def test_joint_strengthen_does_not_block_fate_integration(self):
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
        # Fate integrates a determinate thought/release; joint strengthen is not a gate.
        self.assertEqual(out["decision"], "answer")
        self.assertEqual(out["answer"], "yes")
        self.assertIn("joint_signal_strength", out)
        self.assertTrue(out["joint_signal_strength"]["joint_signal_strengthen"])

    def test_choice_conflict_does_not_withhold_alone_after_verification(self):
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
        # Fate-only release: choice/fuzzy conflict is diagnostic, not a withhold.
        self.assertEqual(out["decision"], "answer")
        self.assertEqual(out["answer"], "yes")
        self.assertEqual(out["choice_signals"]["options"], ["yes", "no"])
        self.assertEqual(out["choice_signals"].get("conflict_reason"), "choice_option_signal_conflict")


class AdaptiveFieldFormationTests(unittest.TestCase):
    QUESTION = (
        "Answer A, B, C, or D. Which statement is right?\n"
        "A. First claim\nB. Second claim\nC. Third claim\nD. Fourth claim"
    )

    def _signals(self, **overrides):
        payload = {
            "is_choice": True,
            "options": {"is_choice": True, "scheme": "latin", "options": ["A", "B", "C", "D"],
                        "option_texts": {}, "source": "question"},
            "option_signals": {"leading": "A", "conflict": False, "signals": {}},
            "line_signals": [],
        }
        payload.update(overrides)
        return payload

    def _field_scores(self, option_fate_scores):
        corpus = ["First claim appears here.", "Second claim appears here."]
        with mock.patch.object(cs, "selection_energy_field", return_value={"winner_label": None}) as field, \
             mock.patch.object(cs, "boost_option_signals", return_value={}):
            cs.collect_official_signals(
                question=self.QUESTION, corpus=corpus,
                option_fate_scores=option_fate_scores,
            )
        return field.call_args.kwargs["field_scores"]

    def test_position_monotonic_scores_do_not_seed_option_field(self):
        scores = self._field_scores({"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.0})
        self.assertEqual(scores, {})

    def test_discriminative_scores_are_span_scaled_before_field(self):
        scores = self._field_scores({"A": 10.0, "B": 8.0, "C": 9.0, "D": 7.0})
        self.assertAlmostEqual(scores["A"], 1.0)
        self.assertAlmostEqual(scores["B"], 1.0 / 3.0, places=4)
        self.assertAlmostEqual(scores["C"], 2.0 / 3.0, places=4)
        self.assertAlmostEqual(scores["D"], 0.0)

    def test_contrast_basins_are_propagated_to_official_signals(self):
        basins = {"A": {"complementary": True, "windows": [{"id": 0}, {"id": 1}]}}
        corpus = ["First claim appears here.", "Second claim appears here."]
        with mock.patch.object(cs, "selection_energy_field", return_value={"winner_label": None}), \
             mock.patch.object(cs, "boost_option_signals", return_value={}):
            signals = cs.collect_official_signals(
                question=self.QUESTION, corpus=corpus,
                option_fate_scores={"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.0},
                contrast_basins=basins,
            )
        self.assertEqual(signals["contrast_basins"], basins)

    def test_near_name_pool_does_not_withhold_choice_output(self):
        from valhalla_server.fate_coverage import decide_official_output

        question = "Answer A or B. Is the code FP16?"
        corpus = ["The special code is FP64."]
        out = decide_official_output(
            question, corpus,
            {"decision": "answer", "reason": "all_facets_fate_verified", "sources": [0]},
            {},
            {"decision": "answer", "answer": "A", "sources": [0], "model_thought": "A"},
            choice_signals=self._signals(),
        )
        self.assertEqual(out["decision"], "answer")
        self.assertEqual(out["answer"], "A")
        self.assertIn(0, out["fate_final"]["channels"]["high_similarity_sources"])


class FieldNativeContrastTests(unittest.TestCase):
    def _field(self, *rows):
        return {"signals": [
            {"id": index, "signal_id": f"s{index}", "line_index": index,
             "score": 0.8, "text": text}
            for index, text in enumerate(rows)
        ]}

    def test_complementary_windows_form_option_basin(self):
        from valhalla_server import field_retrieval

        field = self._field(
            "this is not true for all the baseline models.",
            "the increase in model parameters does not affect the result.",
            "precision, rather than combining different precisions.",
        )
        pairs = [
            ("A", "They use different techniques, but the methods are the same."),
            ("B", "The baseline convolution structure decreases with the increase of noise."),
        ]
        report = field_retrieval.contrast_field(field, pairs)
        self.assertGreater(report["scores"]["B"], 0.0)
        self.assertEqual(report["scores"]["A"], 0.0)
        self.assertTrue(report["basins"]["B"]["complementary"])
        self.assertEqual(len(report["basins"]["B"]["windows"]), 2)

    def test_single_negation_window_is_not_an_attractor(self):
        from valhalla_server import field_retrieval

        field = self._field(
            "algorithms do NOT make assumptions about the background",
            "an unrelated line without any option anchor appears here.",
        )
        pairs = [
            ("C", "The algorithms make assumptions about the background."),
            ("D", "A completely different claim about colors."),
        ]
        report = field_retrieval.contrast_field(field, pairs)
        self.assertEqual(report["scores"]["C"], 0.0)
        self.assertEqual(report["scores"]["D"], 0.0)
        self.assertEqual(len(report["basins"]["C"]["windows"]), 1)

    def test_close_field_terms_and_exact_tokens_are_anchors(self):
        from valhalla_server import field_retrieval

        field = self._field(
            "the lake is not the case for this group.",
            "algorithm instead of thawing was observed on the shore.",
        )
        pairs = [
            ("A", "The lake uses algorithms in winter."),
            ("B", "The river stays warm all year."),
        ]
        report = field_retrieval.contrast_field(field, pairs)
        self.assertGreater(report["scores"]["A"], 0.0)
        self.assertEqual(report["scores"]["B"], 0.0)
        anchors = {anchor for window in report["basins"]["A"]["windows"] for anchor in window["anchors"]}
        self.assertTrue({"lake", "algorithms"} & anchors)

    def test_short_number_units_form_exclusive_anchors(self):
        from valhalla_server import field_retrieval

        field = self._field(
            "this is not true for the 3 years later estimate in the record.",
            "the 3 years later estimate, rather than any earlier one, is shown.",
        )
        pairs = [("A", "3 years later"), ("B", "5 years later")]
        report = field_retrieval.contrast_field(field, pairs)
        self.assertGreater(report["scores"]["A"], 0.0)
        self.assertEqual(report["scores"]["B"], 0.0)
        anchors = {anchor for window in report["basins"]["A"]["windows"] for anchor in window["anchors"]}
        self.assertIn("3years", anchors)
        self.assertNotIn("5years", anchors)

    def test_pure_numeric_sequences_form_anchors(self):
        from valhalla_server import field_retrieval

        field = self._field(
            "the requested order 1243 is not true for this narrative list.",
            "1243 rather than 2341 matches the requested order in the list.",
        )
        pairs = [("A", "1243"), ("B", "2341")]
        report = field_retrieval.contrast_field(field, pairs)
        self.assertGreater(report["scores"]["A"], 0.0)
        self.assertEqual(report["scores"]["B"], 0.0)

    def test_bare_line_numbers_do_not_become_option_anchors(self):
        from valhalla_server import field_retrieval

        field = self._field(
            "line 3 contains a weather report about unrelated cities.",
            "3 records were counted in the appendix, not true for options here.",
        )
        pairs = [("A", "3 years later"), ("B", "5 years later")]
        report = field_retrieval.contrast_field(field, pairs)
        self.assertEqual(report["scores"]["A"], 0.0)
        self.assertEqual(report["scores"]["B"], 0.0)

    def test_numeric_ids_do_not_fuzzy_merge_into_neighbours(self):
        from valhalla_server import field_retrieval

        field = self._field(
            "entity q8870414 is not true for the other member list.",
            "entity q8870414 rather than q319810 appears in the member list.",
        )
        pairs = [
            ("A", "Q319810"), ("B", "Q8870414"),
            ("C", "Q443019"), ("D", "Q999111"),
        ]
        report = field_retrieval.contrast_field(field, pairs)
        self.assertGreater(report["scores"]["B"], 0.0)
        self.assertEqual(report["scores"]["A"], 0.0)
        self.assertEqual(report["scores"]["D"], 0.0)

    def test_fuzzy_domination_averted_admits_single_strong_window(self):
        from valhalla_server import field_retrieval

        field = self._field("this is not true for all the baseline models.")
        pairs = [
            ("A", "The baseline convolution structure decreases with noise."),
            ("B", "No shared term here at all."),
        ]
        fuzzy = {"domination_averted": True, "joint_candidate": {"option": "A"}}
        self.assertEqual(field_retrieval.contrast_windows(field, pairs)["A"], 0.0)
        self.assertGreater(
            field_retrieval.contrast_windows(field, pairs, fuzzy=fuzzy)["A"], 0.0
        )

    def test_contrast_basin_enables_fate_structure_completion(self):
        from valhalla_server.fate_coverage import weak_but_large_structure

        basins = {
            "A": {
                "complementary": True,
                "windows": [{"id": 0}, {"id": 1}],
                "line_indexes": [0, 1],
            }
        }
        self.assertTrue(weak_but_large_structure({}, {"contrast_basins": basins}))
        self.assertFalse(weak_but_large_structure({}, {}))


if __name__ == "__main__":
    unittest.main()
