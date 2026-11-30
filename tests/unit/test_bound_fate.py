"""Unit tests for official Fate probes on the one bound model."""
from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from valhalla_server import bound_fate, model_binding
from valhalla_server.model_binding import Binding, Completion


def _completion(text, *, model="mistral-24b-valhalla-q4", prompt=100, completion=20):
    return Completion(
        text=text,
        model=model,
        usage={"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
        raw={"model": model},
        binding=Binding(model=model, base_url="http://127.0.0.1:18082/v1", protocol="openai_compatible"),
    )


class BoundFateTests(unittest.TestCase):
    def setUp(self):
        # These tests exercise the legacy line-probe fallback. The natural
        # structure field is the default main mode, so disable it explicitly.
        legacy = patch.dict(os.environ, {"VALHALLA_STRUCTURE_FIELD": "0"})
        legacy.start()
        self.addCleanup(legacy.stop)
        bound_fate.drain_calls()
        model_binding.unbind()
        model_binding.bind_local(
            model="mistral-24b-valhalla-q4",
            base_url="http://127.0.0.1:18082/v1",
        )

    def tearDown(self):
        bound_fate.drain_calls()
        model_binding.unbind()

    def test_incubate_preserves_lines_and_does_not_infer(self):
        lines = ["alpha source", "beta source"]
        with patch("valhalla_server.evidence.internal.infer") as infer:
            session = bound_fate.incubate(lines)
            infer.assert_not_called()
        self.assertEqual(session["corpus"], lines)
        self.assertEqual(session["probe_backend"], "bound_model")

    def test_infer_question_scores_with_bound_complete(self):
        lines = ["The approved probe for Mira Basin North-24 is PR-318.", "Unrelated weather note."]

        def fake_complete(messages, **kwargs):
            payload = json.loads(messages[1]["content"])
            ids = [row["id"] for row in payload["lines"]]
            scores = [{"id": i, "score": 8.0 if i == 0 else 0.2} for i in ids]
            return _completion(json.dumps({"scores": scores}))

        with patch("valhalla_server.bound_fate.bound_complete", side_effect=fake_complete), \
             patch("valhalla_server.model_binding.token_count", side_effect=lambda text, **k: max(1, len(text) // 8)):
            session = bound_fate.incubate(lines)
            row, returned = bound_fate.infer_question(session, "Which probe is approved for Mira Basin North-24?")
        self.assertEqual(returned["corpus"], lines)
        self.assertEqual(row["probe_backend"], "bound_model")
        self.assertEqual(row["fog_decision"]["reason"], "bound_model_ready")
        self.assertEqual(row["retrieval_corpus_idx"], 0)
        self.assertEqual((row["fate_grasp"] or {})["alg_delta_rel"], bound_fate.MARGIN_FLOOR)
        self.assertEqual((row["fate_grasp"] or {})["alg_delta_rel_source"], "official_bound_model_margin_floor")
        calls = row["probe_calls"]
        self.assertTrue(calls)
        self.assertTrue(all(c.get("ok") for c in calls))
        self.assertEqual(calls[0]["model"], "mistral-24b-valhalla-q4")
        self.assertEqual(calls[0]["base_url"], "http://127.0.0.1:18082/v1")
        self.assertEqual(calls[0]["reported_model"], "mistral-24b-valhalla-q4")
        self.assertIn("usage", calls[0])

    def test_window_limit_splits_a_batch(self):
        lines = [f"line {i} with enough text" for i in range(4)]
        attempts = {"n": 0}

        def fake_complete(messages, **kwargs):
            payload = json.loads(messages[1]["content"])
            attempts["n"] += 1
            if len(payload["lines"]) > 1:
                raise RuntimeError("Local judge returned HTTP 400 possible context-window limit of the bound model; n_ctx is not raised here.")
            scores = [{"id": row["id"], "score": 1.0 + row["id"]} for row in payload["lines"]]
            return _completion(json.dumps({"scores": scores}))

        with patch("valhalla_server.bound_fate.bound_complete", side_effect=fake_complete), \
             patch("valhalla_server.bound_fate._pack_batches", return_value=[[(i, lines[i]) for i in range(4)]]):
            session = bound_fate.incubate(lines)
            row, _ = bound_fate.infer_question(session, "What is listed?")
        self.assertEqual(len(row["fate_grasp"]["candidate_indices"]), 4)
        self.assertGreaterEqual(attempts["n"], 5)  # one failing full batch, then recursive splits to singles

    def test_evidence_incubate_uses_bound_backend_when_bound(self):
        from valhalla_server.evidence import _incubate
        with patch("valhalla_server.evidence.internal.infer") as infer:
            session, alignment = _incubate(["keep this line"], {})
            infer.assert_not_called()
        self.assertEqual(session["corpus"], ["keep this line"])
        self.assertEqual(alignment.reason, "identical")
        self.assertEqual(session["probe_backend"], "bound_model")

    def test_parse_empty_array_is_incomplete_and_keeps_no_positives(self):
        scores, missing = bound_fate.parse_score_payload('{"scores": []}', {0, 1, 2})
        self.assertEqual(scores, {})
        self.assertEqual(missing, {0, 1, 2})

    def test_parse_zeros_are_present_but_not_positive(self):
        raw = json.dumps({"scores": [{"id": 0, "score": 0}, {"id": 1, "score": 0}]})
        scores, missing = bound_fate.parse_score_payload(raw, {0, 1})
        self.assertEqual(scores, {})
        self.assertEqual(missing, set())

    def test_parse_keeps_positive_scores_and_reports_missing_ids(self):
        raw = json.dumps({"scores": [{"id": 1, "score": 10}, {"id": 2, "score": 0.0}]})
        scores, missing = bound_fate.parse_score_payload(raw, {0, 1, 2})
        self.assertEqual(scores, {1: 10.0})
        self.assertEqual(missing, {0})

    def test_empty_scores_array_retries_and_uses_the_second_response(self):
        lines = ["Mira Basin North-24 is approved for probe PR-318.", "Unrelated weather note."]
        attempts = {"n": 0}

        def fake_complete(messages, **kwargs):
            attempts["n"] += 1
            payload = json.loads(messages[1]["content"])
            ids = [row["id"] for row in payload["lines"]]
            self.assertIn("ids_required", payload)
            if attempts["n"] == 1:
                return _completion(json.dumps({"scores": []}))
            self.assertTrue(payload.get("instruction"))
            scores = [{"id": i, "score": 9.0 if i == 0 else 0.0} for i in ids]
            return _completion(json.dumps({"scores": scores}))

        with patch("valhalla_server.bound_fate.bound_complete", side_effect=fake_complete), \
             patch("valhalla_server.model_binding.token_count", side_effect=lambda text, **k: max(1, len(text) // 8)):
            session = bound_fate.incubate(lines)
            row, _ = bound_fate.infer_question(session, "Which probe is approved for Mira Basin North-24?")
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(row["retrieval_corpus_idx"], 0)
        self.assertEqual(row["fog_decision"]["reason"], "bound_model_ready")
        self.assertTrue((row["probe_calls"] or [])[0].get("retried"))
        self.assertEqual((row["probe_calls"] or [])[0].get("missing_ids"), [])

    def test_schema_requires_one_score_per_line(self):
        schema = bound_fate._schema_for([2, 9, 41])
        scores = schema["properties"]["scores"]
        self.assertEqual(scores["required"], ["2", "9", "41"])
        self.assertEqual(set(scores["properties"]), {"2", "9", "41"})
        self.assertFalse(scores["additionalProperties"])

    def test_keyed_scores_preserve_global_source_addresses_and_explicit_zeros(self):
        scores, missing = bound_fate.parse_score_payload('{"scores":{"2":8,"9":0,"999":10}}', {2, 9})
        self.assertEqual(scores, {2: 8.0})
        self.assertEqual(missing, set())

    def test_activate_stamps_the_bound_model(self):
        import tempfile
        from pathlib import Path as P
        from valhalla_server import evidence, internal
        from valhalla_server.sessions import SessionStore
        tmp = tempfile.TemporaryDirectory()
        store = SessionStore(P(tmp.name) / "sessions.db")
        internal.configure_store(store)
        try:
            key = evidence.workspace_key("local", "stamp", "workspace")
            document = evidence.parse_document({
                "title": "Stamp", "version": "v1",
                "text": "Mira Basin North-24 is approved for probe PR-318.",
            })
            result = evidence.activate(key, None, document)
            self.assertEqual(result.get("probe_backend"), "bound_model")
            self.assertEqual((result.get("model_binding") or {}).get("model"), "mistral-24b-valhalla-q4")
            self.assertEqual((result.get("model_binding") or {}).get("base_url"), "http://127.0.0.1:18082/v1")
        finally:
            internal.configure_store(None)
            store.close()
            tmp.cleanup()

    def test_evidence_query_uses_reverse_system_prompt(self):
        self.assertTrue(bound_fate.looks_like_evidence_query(
            "source_id=s-1 | authority=operations-register | Avocet Port-69: authorized value = 35 kg."
        ))
        self.assertFalse(bound_fate.looks_like_evidence_query(
            "What is the current payload ceiling of Avocet Port-69?"
        ))
        self.assertEqual(
            bound_fate._system_prompt("source_id=s-1 | authority=ops | text"),
            bound_fate.REVERSE_SYSTEM,
        )
        self.assertEqual(
            bound_fate._system_prompt("Which probe is approved for Mira Basin North-24?"),
            bound_fate.PROBE_SYSTEM,
        )

    def test_tie_break_probe_distinguishes_equal_top_scores(self):
        lines = [
            "Wren Schema-51: authorized value = RT-327.",
            "Wren Schema-51: authorized value = RT-723. This record explicitly supersedes the older record.",
        ]
        attempts = {"n": 0}

        def fake_complete(messages, **kwargs):
            attempts["n"] += 1
            payload = json.loads(messages[1]["content"])
            ids = [row["id"] for row in payload["lines"]]
            if payload.get("instruction") and "same score" in payload["instruction"]:
                scores = [{"id": i, "score": 10.0 if i == 1 else 6.0} for i in ids]
            else:
                scores = [{"id": i, "score": 10.0} for i in ids]
            return _completion(json.dumps({"scores": scores}))

        with patch("valhalla_server.bound_fate.bound_complete", side_effect=fake_complete), \
             patch("valhalla_server.model_binding.token_count", side_effect=lambda text, **k: max(1, len(text) // 8)):
            session = bound_fate.incubate(lines)
            row, _ = bound_fate.infer_question(session, "Which retention policy is current for Wren Schema-51?")
        self.assertGreaterEqual(attempts["n"], 2)
        self.assertEqual(row["retrieval_corpus_idx"], 1)
        self.assertEqual(row["fate_grasp"]["candidate_indices"][0], 1)
        self.assertGreater(row["fate_grasp"]["candidate_scores"][0], row["fate_grasp"]["candidate_scores"][1])
        self.assertTrue(any(c.get("tie_break") for c in (row["probe_calls"] or [])))

    def test_explicit_supersession_among_requires_a_real_supersedes_link(self):
        conflict = [
            "source_id=s-a | authority=operations-register | effective_date=2026-11-20 | Aster Gate-87: authorized value = RC-238.",
            "source_id=s-b | authority=operations-register | effective_date=2026-11-20 | Aster Gate-87: authorized value = RC-832.",
        ]
        self.assertFalse(bound_fate.explicit_supersession_among(conflict, [0, 1]))
        resolved = [
            "source_id=s-6f86aedf8b782579 | authority=operations-register | effective_date=2026-11-18 | Wren Schema-51: authorized value = RT-327.",
            "source_id=s-96750504b3cf4954 | authority=operations-register | effective_date=2026-11-22 | supersedes=s-6f86aedf8b782579 | Wren Schema-51: authorized value = RT-723. This record explicitly supersedes s-6f86aedf8b782579 for the same attribute.",
        ]
        self.assertTrue(bound_fate.explicit_supersession_among(resolved, [0, 1]))
        phrase_only = [
            "Wren Schema-51: authorized value = RT-327.",
            "Wren Schema-51: authorized value = RT-723. This record explicitly supersedes the older record.",
        ]
        self.assertTrue(bound_fate.explicit_supersession_among(phrase_only, [0, 1]))

    def test_unresolved_equal_date_conflict_keeps_the_tie(self):
        lines = [
            "source_id=s-a | authority=operations-register | effective_date=2026-11-20 | Aster Gate-87: authorized value = RC-238.",
            "source_id=s-b | authority=operations-register | effective_date=2026-11-20 | Aster Gate-87: authorized value = RC-832.",
        ]
        attempts = {"n": 0}

        def fake_complete(messages, **kwargs):
            attempts["n"] += 1
            payload = json.loads(messages[1]["content"])
            ids = [row["id"] for row in payload["lines"]]
            if payload.get("instruction"):
                self.fail("tie-break must not run on unresolved equal-date conflicts")
            return _completion(json.dumps({"scores": [{"id": i, "score": 10.0} for i in ids]}))

        with patch("valhalla_server.bound_fate.bound_complete", side_effect=fake_complete), \
             patch("valhalla_server.model_binding.token_count", side_effect=lambda text, **k: max(1, len(text) // 8)):
            session = bound_fate.incubate(lines)
            row, _ = bound_fate.infer_question(session, "Which recovery plan is current for Aster Gate-87?")
        self.assertEqual(attempts["n"], 1)
        self.assertEqual(row["fate_grasp"]["candidate_scores"], [10.0, 10.0])
        self.assertFalse(any(c.get("tie_break") for c in (row["probe_calls"] or [])))

    def test_official_verify_withholds_unresolved_conflict_ties(self):
        from valhalla_server.fate_coverage import verify
        question = "Which recovery plan is current for Aster Gate-87?"
        lines = [
            "source_id=s-a | authority=operations-register | effective_date=2026-11-20 | Aster Gate-87: authorized value = RC-238.",
            "source_id=s-b | authority=operations-register | effective_date=2026-11-20 | Aster Gate-87: authorized value = RC-832.",
        ]
        session = bound_fate.incubate(lines)
        row = {
            "fog_decision": {"decision": "emit", "reason": "bound_model_ready"},
            "fate_grasp": {
                "candidate_indices": [0, 1],
                "candidate_scores": [10.0, 10.0],
                "alg_delta_rel": bound_fate.MARGIN_FLOOR,
                "alg_delta_rel_source": "official_bound_model_margin_floor",
                "probe_backend": "bound_model",
            },
            "retrieval_corpus_idx": 0,
        }

        def probe(_query):
            return row, session

        def prepare_reverse(*_args, **_kwargs):
            self.fail("reverse must not run after official forward_signal_tie")

        result = verify(question, [question], lines, probe, prepare_reverse)
        self.assertNotEqual(result.get("decision"), "answer")
        reasons = [facet.get("reason") for facet in (result.get("facets") or [])]
        self.assertTrue(any(reason in {"forward_signal_tie", "multi_strength_compared"} for reason in reasons), reasons)
        # Historical: verify withheld a forward tie. Product: compare, do not use it as the emit gate.


if __name__ == "__main__":
    unittest.main()
