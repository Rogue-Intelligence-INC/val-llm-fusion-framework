import unittest
from unittest.mock import Mock, patch

from valhalla_server import evidence_completion as ec
from valhalla_server import prompt_budget
from valhalla_server.evidence_completion import _canonical_prompt, complete


CORPUS = ["Statement from the first source.", "Statement from the second source."]


def native_row(decision="emit"):
    return {"fog_decision": {"decision": decision}, "retrieval_corpus_idx": 0, "answer": CORPUS[0],
            "fate_grasp": {"candidate_indices": [0, 1], "candidate_scores": [1.7, 1.2]}}


class EvidenceCompletionTests(unittest.TestCase):
    def test_native_conflict_cannot_be_overridden_by_a_model(self):
        row = native_row("abstain")
        row["fog_decision"]["reason"] = "fate_native_conflict"
        row["fate_grasp"]["conflict"] = {"sources": [0, 1]}
        model = Mock(return_value={"decision": "complete", "sources": [0, 1]})
        result = complete(row, {}, CORPUS, "question", judge=model, recheck=model)
        self.assertEqual(result["reason"], "fate_native_conflict")
        self.assertEqual(result["judge_attempts"], 0)
        self.assertEqual(result["sources"], [])
        model.assert_not_called()

    def test_only_explicit_abstention_can_trigger_one_recheck(self):
        recheck = Mock(return_value={"decision": "complete", "sources": [1]})
        first = Mock(return_value={"decision": "abstain", "sources": []})
        result = complete(native_row(), {}, CORPUS, "question", judge=first, recheck=recheck)
        self.assertEqual(result["sources"], [1])
        self.assertEqual(result["judge_attempts"], 2)
        first.assert_called_once()
        recheck.assert_called_once_with(*first.call_args.args)
        recheck.reset_mock()
        for decision in ({"decision": "complete", "sources": [0]}, {"decision": "complete", "sources": [99]}):
            result = complete(native_row(), {}, CORPUS, "question", judge=lambda *_: decision, recheck=recheck)
            self.assertEqual(result["judge_attempts"], 1)
        recheck.assert_not_called()

    def test_semantic_prompt_is_independent_of_rank_and_corpus_offsets(self):
        lines = [{"id": 18, "text": CORPUS[0]}, {"id": 6, "text": CORPUS[1]}]
        first, mapping = _canonical_prompt("question", {}, lines)
        moved = [{"id": idx, "text": line["text"]} for idx, line in enumerate(reversed(lines))]
        second, new_mapping = _canonical_prompt("question", {}, moved)
        self.assertEqual(first, second)
        self.assertEqual(mapping, {0: 18, 1: 6})
        self.assertEqual(new_mapping, {0: 1, 1: 0})

    def test_checks_supplements_even_when_highest_is_admissible(self):
        semantic = Mock(return_value={"decision": "complete", "sources": [0, 1]})
        with patch("valhalla_server.evidence_completion.select_group", return_value={"selected_signals": [], "containers": []}):
            result = complete(native_row(), {}, CORPUS, "Give both facts", judge=semantic)
        self.assertEqual(result["primary"]["sources"], [0])
        self.assertEqual(result["sources"], [0, 1])
        semantic.assert_called_once()

    def test_can_replace_or_answer_without_a_primary(self):
        for decision in ("emit", "abstain"):
            with self.subTest(decision=decision):
                result = complete(native_row(decision), {}, CORPUS, "What does the second source say?",
                                  judge=lambda *_: {"decision": "complete", "sources": [1]})
                self.assertEqual(result["decision"], "answer")
                self.assertEqual(result["sources"], [1])

    def test_hybrid_returns_written_answer_with_distinct_fate_sources(self):
        model = Mock(return_value={"decision": "complete", "answer": "A concise answer.", "sources": [1, 0]})
        result = complete(native_row(), {}, CORPUS, "question", judge=model, synthesize=True)
        self.assertEqual(result["answer"], "A concise answer.")
        self.assertEqual(result["sources"], [1, 0])
        self.assertEqual(result["judge_attempts"], 1)
        model.assert_called_once()

    def test_hybrid_abstention_and_invalid_citations_are_not_retried(self):
        recheck = Mock()
        for proposal, reason in (
            ({"decision": "abstain", "answer": "", "sources": []}, "insufficient_or_conflicting_evidence"),
            ({"decision": "complete", "answer": "Unsupported.", "sources": [99]}, "invalid_evidence_selection"),
            ({"decision": "complete", "answer": " ", "sources": [0]}, "invalid_evidence_selection"),
        ):
            with self.subTest(proposal=proposal):
                result = complete(native_row(), {}, CORPUS, "question", judge=lambda *_: proposal,
                                  recheck=recheck, synthesize=True)
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["judge_attempts"], 1)
                self.assertEqual(result["sources"], [])
        recheck.assert_not_called()

    def test_rejects_foreign_ids_duplicates_and_unavailable_judge(self):
        for ids in ([2], [0, 0], [True]):
            with self.subTest(ids=ids):
                result = complete(native_row(), {}, CORPUS, "question",
                                  judge=lambda *_: {"decision": "complete", "sources": ids})
                self.assertEqual(result["reason"], "invalid_evidence_selection")
                self.assertEqual(result["sources"], [])
        fail = Mock(side_effect=TimeoutError)
        self.assertEqual(complete(native_row(), {}, CORPUS, "question", judge=fail)["reason"], "local_judge_failed")

    def test_no_candidates_skips_model_and_missing_fact_withholds(self):
        semantic = Mock(return_value={"decision": "abstain", "sources": []})
        self.assertEqual(complete({}, {}, CORPUS, "question", judge=semantic)["reason"], "no_fate_candidates")
        semantic.assert_not_called()
        self.assertEqual(complete(native_row(), {}, CORPUS, "question", judge=semantic)["reason"],
                         "insufficient_or_conflicting_evidence")

    def test_usage_metadata_is_not_an_invalid_selection(self):
        result = complete(
            native_row(), {}, CORPUS, "Give both facts",
            judge=lambda *_: {"decision": "complete", "sources": [0, 1],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
        )
        self.assertEqual(result["decision"], "answer")
        self.assertEqual(result["sources"], [0, 1])
        self.assertEqual(result["reason"], "selected_complete_source_evidence")

    def test_include_indexes_adds_unscored_conflicting_records(self):
        row = {
            "fog_decision": {"decision": "emit"},
            "retrieval_corpus_idx": 0,
            "answer": CORPUS[0],
            "fate_grasp": {"candidate_indices": [0], "candidate_scores": [2.0]},
        }
        seen = {}

        def judge(_question, _primary, candidates):
            seen["ids"] = [item["id"] for item in candidates]
            seen["methods"] = {item["id"]: item.get("method") for item in candidates}
            return {"decision": "abstain", "sources": []}

        result = complete(row, {}, CORPUS, "question", judge=judge, include_indexes=[0, 1])
        self.assertIn(0, seen["ids"])
        self.assertIn(1, seen["ids"])
        self.assertEqual(seen["methods"][1], "dual_strength_signal")
        self.assertEqual(result["reason"], "insufficient_or_conflicting_evidence")
        self.assertTrue(result["judge_called"])
        self.assertEqual({item["id"] for item in result["candidates"]}, {0, 1})

    def test_noncanonical_judge_prompt_is_context_bounded(self):
        seen = {}
        with patch.object(prompt_budget, "JUDGE_TOKEN_BUDGET", 4):
            def fake_request(record, **_kwargs):
                seen["record"] = record
                return {"decision": "abstain", "sources": []}

            with patch.object(ec, "_local_request", fake_request):
                proposal = ec.local_judge(
                    "Q" * 9000, {"answer": "A" * 9000},
                    [{"id": 17, "text": "L" * 9000}],
                )
        record = seen["record"]
        self.assertEqual(proposal["decision"], "abstain")
        self.assertLessEqual(len(record["question"]), 4000)
        self.assertLessEqual(len(record["primary"]), 4000)
        self.assertIn(prompt_budget.OMISSION_MARKER.strip(), record["candidates"][0]["text"])
        self.assertLessEqual(len(record["candidates"][0]["text"]), prompt_budget.MIN_ITEM_CHARS)

