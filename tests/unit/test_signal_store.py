"""Dynamic signal paging: pure index, sidecar, and default-on integration guards."""
from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from valhalla_server import bound_fate, structure_signal_field
from valhalla_server.sessions import SessionKey, SessionStore
from valhalla_server.signal_store import SignalStore, corpus_fingerprint


def _unit(uid: int, text: str, line: int | None = None) -> dict:
    return {
        "id": uid,
        "seq_index": uid,
        "line_index": line if line is not None else uid,
        "offset": 0,
        "signal_id": f"sig-{uid}",
        "text": text,
    }


class PagingFlagTests(unittest.TestCase):
    def test_paging_is_default_on_with_explicit_fallback(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(structure_signal_field._paging_enabled())
        with mock.patch.dict(
            os.environ, {"VALHALLA_DYNAMIC_SIGNAL_PAGING": "1"}, clear=True
        ):
            self.assertTrue(structure_signal_field._paging_enabled())
        for raw in ("0", "false", "no", "off"):
            with mock.patch.dict(
                os.environ, {"VALHALLA_DYNAMIC_SIGNAL_PAGING": raw}, clear=True
            ):
                self.assertFalse(structure_signal_field._paging_enabled())

    def test_single_page_skips_nominator(self):
        corpus = ["alpha line", "beta line"]
        token_count = lambda value: max(1, (len(value) + 3) // 4)

        def assign(_query, batch):
            return ({unit["id"]: 5.0 for unit in batch}, {"ok": True})

        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(structure_signal_field.model_binding, "token_count",
                               token_count), \
             mock.patch.object(structure_signal_field, "_assign_batch",
                               side_effect=assign), \
             mock.patch.object(SignalStore, "nominate",
                               side_effect=AssertionError("nominator must stay idle")):
            result = structure_signal_field._paged_assign(
                "alpha question", corpus, pairs=[], sidecar=None
            )
        self.assertIsNotNone(result)
        self.assertEqual(result["pages"], 1)
        self.assertEqual(result["loaded"], [0, 1])
        self.assertEqual(result["scores"], {0: 5.0, 1: 5.0})


class SignalStoreTests(unittest.TestCase):
    def test_exact_identifier_line_is_pinned_first(self):
        units = [
            _unit(0, "an unrelated log entry about weather in the city"),
            _unit(1, "the exact magic number AX-91 was approved here"),
            _unit(2, "another generic statement about the same topic"),
        ]
        store = SignalStore(units)
        first = store.nominate(
            "What is the exact magic number AX-91?",
            exact_indexes=[1],
            limit=2,
        )
        self.assertEqual(first[0], 1)

    def test_bare_line_number_is_not_an_anchor(self):
        units = [
            _unit(0, "the target signal mentions alpha and other ordinary words here", 0),
            _unit(1, "an unrelated filler sentence with no useful anchor words at all", 7),
        ]
        store = SignalStore(units)
        question = "What is on line 7? alpha?"
        self.assertEqual(store.nominate(question, limit=1), [0])
        self.assertEqual(store.nominate(question, exact_indexes=[7], limit=1), [1])

    def test_complementary_choice_window_is_nominated_after_anchor_window(self):
        units = [
            _unit(0, "the 3 years later value is not true for this record."),
            _unit(1, "5 years later, rather than 3 years later, matches the file."),
            _unit(2, "the sky is blue and the river is wide."),
        ]
        store = SignalStore(units)
        pairs = [("A", "3 years later"), ("B", "5 years later")]
        scores = {0: 10.0}
        first = store.nominate(
            "A. 3 years later\nB. 5 years later",
            pairs=pairs,
            scores=scores,
            loaded={0},
            limit=2,
        )
        self.assertIn(1, first)

    def test_sidecar_round_trip_rejects_changed_corpus(self):
        corpus = ["AX-91 is approved", "old value"]
        store = SignalStore.build("question", corpus, [_unit(0, corpus[0], 0)])
        raw = store.to_dict()
        restored = SignalStore.from_dict(raw, corpus)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.units, store.units)
        self.assertIsNone(SignalStore.from_dict(raw, ["AX-92 is approved", "old value"]))

    def test_store_has_no_answer_or_winner_state(self):
        store = SignalStore([_unit(0, "candidate text")])
        dumped = store.to_dict()
        self.assertNotIn("answer", dumped)
        self.assertNotIn("best", dumped)
        self.assertNotIn("winner", dumped)


class TokenWindowTests(unittest.TestCase):
    def test_paging_mode_cuts_long_lines_by_token_budget(self):
        text = " ".join(f"word{index}" for index in range(480))
        env = {
            "VALHALLA_DYNAMIC_SIGNAL_PAGING": "1",
            "VALHALLA_STRUCTURE_UNIT_TOKENS": "256",
        }
        side_effect = lambda value: max(1, (len(value) + 3) // 4)
        with mock.patch.dict(os.environ, env, clear=False), \
             mock.patch.object(structure_signal_field.model_binding, "token_count",
                               side_effect=side_effect):
            units = structure_signal_field.build_units([text])
        self.assertGreater(len(units), 1)
        self.assertTrue(all(side_effect(unit["text"]) <= 256 for unit in units))
        self.assertEqual(units[0]["offset"], 0)
        for left, right in zip(units, units[1:]):
            self.assertEqual(left["offset"] + len(left["text"]), right["offset"])

    def test_configured_unit_token_budget_is_clamped(self):
        with mock.patch.dict(os.environ, {"VALHALLA_STRUCTURE_UNIT_TOKENS": "100000"}, clear=False):
            self.assertEqual(structure_signal_field._unit_token_budget(), 900)
        with mock.patch.dict(os.environ, {"VALHALLA_STRUCTURE_UNIT_TOKENS": "1"}, clear=False):
            self.assertEqual(structure_signal_field._unit_token_budget(), 256)

    def test_default_mode_keeps_char_windows_and_never_calls_tokenizer(self):
        text = "x" * (structure_signal_field.WINDOW_CHARS * 3)
        with mock.patch.dict(os.environ, {"VALHALLA_DYNAMIC_SIGNAL_PAGING": "0"}, clear=False), \
             mock.patch.object(structure_signal_field.model_binding, "token_count",
                               side_effect=AssertionError("tokenizer must stay idle")):
            units = structure_signal_field.build_units([text])
        self.assertEqual(len(units), 3)
        self.assertEqual([unit["offset"] for unit in units],
                         [0, structure_signal_field.WINDOW_CHARS,
                          structure_signal_field.WINDOW_CHARS * 2])


class SessionSignalSidecarTests(unittest.TestCase):
    def test_sidecar_is_tenant_isolated_and_dropped_with_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp) / "sessions.db")
            try:
                key = SessionKey("alpha", "s1", "m1")
                other = SessionKey("beta", "s1", "m1")
                index = {"corpus_sha256": corpus_fingerprint(["a"]), "units": []}
                store.put_signal_index(key, index)
                self.assertEqual(store.signal_index(key), index)
                self.assertIsNone(store.signal_index(other))
                store.drop(key)
                self.assertIsNone(store.signal_index(key))
            finally:
                store.close()


    def test_legacy_session_db_is_migrated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.db"
            db = sqlite3.connect(str(path))
            db.execute(
                "CREATE TABLE sessions (tenant TEXT, session_id TEXT, model TEXT, "
                "session TEXT, corpus TEXT, media TEXT, created REAL, updated REAL, "
                "PRIMARY KEY (tenant, session_id, model))"
            )
            db.commit()
            db.close()
            store = SessionStore(path)
            try:
                key = SessionKey("alpha", "legacy", "m1")
                store.put_signal_index(key, {"version": 1, "units": []})
                self.assertEqual(store.signal_index(key), {"version": 1, "units": []})
            finally:
                store.close()


class DynamicPagingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.corpus = [f"line {index} carries ordinary notes" for index in range(12)]
        self.question = "What is listed?"
        self.token_count = mock.Mock(side_effect=lambda text: max(1, (len(text) + 3) // 4))

    def _status(self, **_kwargs):
        return {"bound": True, "model": "test", "base_url": "http://localhost/v1"}

    def test_paging_is_opt_in_and_loads_only_gravity_units(self):
        env = {
            "VALHALLA_DYNAMIC_SIGNAL_PAGING": "1",
            "VALHALLA_SIGNAL_PAGE_SIZE": "2",
            "VALHALLA_SIGNAL_MAX_PAGES": "2",
            "VALHALLA_STRUCTURE_UNIT_TOKENS": "1000",
        }
        store = SessionStore(":memory:")
        assignments = []

        def fake_assign(question, batch):
            assignments.append([unit["id"] for unit in batch])
            return ({unit["id"]: 10.0 for unit in batch},
                    {"purpose": "fate_signal_page_assign", "ok": True})

        try:
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(structure_signal_field.model_binding, "token_count",
                                   self.token_count), \
                 mock.patch.object(structure_signal_field, "status",
                                   side_effect=self._status), \
                 mock.patch.object(structure_signal_field, "_assign_batch",
                                   side_effect=fake_assign), \
                 mock.patch.object(structure_signal_field, "_read_field_answer",
                                   return_value=({}, {"ok": False})):
                _, field = structure_signal_field.assign_and_compute(
                    self.question, self.corpus, cache={},
                    session_key=SessionKey("alpha", "s1", "m1"), store=store,
                )
            paging = field["signal_paging"]
            self.assertTrue(paging["enabled"])
            self.assertEqual(paging["window_kind"], "token")
            self.assertTrue(paging["sidecar_saved"])
            self.assertLessEqual(len(paging["loaded"]), 4)
            self.assertLess(len(assignments), len(self.corpus))
            sidecar = store.signal_index(SessionKey("alpha", "s1", "m1"))
            self.assertIsNotNone(sidecar)
            self.assertEqual(sidecar["corpus_sha256"], corpus_fingerprint(self.corpus))
        finally:
            store.close()

    def test_sidecar_assignment_is_reused_on_a_second_turn(self):
        env = {
            "VALHALLA_DYNAMIC_SIGNAL_PAGING": "1",
            "VALHALLA_SIGNAL_PAGE_SIZE": "3",
            "VALHALLA_SIGNAL_MAX_PAGES": "2",
            "VALHALLA_STRUCTURE_UNIT_TOKENS": "1000",
        }
        store = SessionStore(":memory:")
        key = SessionKey("alpha", "s2", "m1")
        calls = []

        def fake_assign(question, batch):
            calls.append([unit["id"] for unit in batch])
            return ({unit["id"]: 8.0 for unit in batch}, {"ok": True})

        try:
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(structure_signal_field.model_binding, "token_count",
                                   self.token_count), \
                 mock.patch.object(structure_signal_field, "status",
                                   side_effect=self._status), \
                 mock.patch.object(structure_signal_field, "_assign_batch",
                                   side_effect=fake_assign), \
                 mock.patch.object(structure_signal_field, "_read_field_answer",
                                   return_value=({}, {"ok": False})):
                structure_signal_field.assign_and_compute(
                    self.question, self.corpus, cache={}, session_key=key, store=store,
                )
                first_calls = len(calls)
                _, second = structure_signal_field.assign_and_compute(
                    self.question, self.corpus, cache={}, session_key=key, store=store,
                )
            self.assertGreater(first_calls, 0)
            self.assertEqual(len(calls), first_calls)
            self.assertTrue(second["signal_paging"]["reused"])
        finally:
            store.close()

    def test_unloaded_units_cannot_form_the_winner(self):
        self.corpus = [
            "ordinary statement without the target word here",
            "ZEBRA is the secret word hidden in this line",
        ]
        self.question = "What is the secret word ZEBRA?"
        env = {
            "VALHALLA_DYNAMIC_SIGNAL_PAGING": "1",
            "VALHALLA_SIGNAL_PAGE_SIZE": "1",
            "VALHALLA_SIGNAL_MAX_PAGES": "1",
            "VALHALLA_STRUCTURE_UNIT_TOKENS": "1000",
        }
        store = SessionStore(":memory:")

        def fake_assign(question, batch):
            return ({unit["id"]: 10.0 for unit in batch}, {"ok": True})

        try:
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(structure_signal_field.model_binding, "token_count",
                                   self.token_count), \
                 mock.patch.object(structure_signal_field, "status",
                                   side_effect=self._status), \
                 mock.patch.object(SignalStore, "nominate", return_value=[0]), \
                 mock.patch.object(structure_signal_field, "_assign_batch",
                                   side_effect=fake_assign), \
                 mock.patch.object(structure_signal_field, "_read_field_answer",
                                   return_value=({}, {"ok": False})):
                _, field = structure_signal_field.assign_and_compute(
                    self.question, self.corpus, cache={},
                    session_key=SessionKey("alpha", "s4", "m1"), store=store,
                )
            self.assertEqual([row["id"] for row in field["signals"]], [0])
            self.assertEqual(field["metrics"]["winner_id"], 0)
            self.assertEqual(field["constraint"]["winner_id"], 0)
            self.assertNotIn("ZEBRA", str(field["signals"]))
            self.assertEqual(field["signal_paging"]["total_units"], 2)
        finally:
            store.close()

    def test_failed_paging_falls_back_to_the_full_read(self):
        env = {
            "VALHALLA_DYNAMIC_SIGNAL_PAGING": "1",
            "VALHALLA_SIGNAL_PAGE_SIZE": "2",
            "VALHALLA_SIGNAL_MAX_PAGES": "2",
            "VALHALLA_STRUCTURE_UNIT_TOKENS": "1000",
        }
        store = SessionStore(":memory:")
        seen = []

        def fake_assign(question, batch):
            seen.append([unit["id"] for unit in batch])
            return ({unit["id"]: 5.0 for unit in batch}, {"ok": True})

        try:
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(structure_signal_field.model_binding, "token_count",
                                   self.token_count), \
                 mock.patch.object(structure_signal_field, "status",
                                   side_effect=self._status), \
                 mock.patch.object(structure_signal_field, "_paged_assign",
                                   side_effect=RuntimeError("paging unavailable")), \
                 mock.patch.object(structure_signal_field, "_assign_batch",
                                   side_effect=fake_assign), \
                 mock.patch.object(structure_signal_field, "_read_field_answer",
                                   return_value=({}, {"ok": False})):
                _, field = structure_signal_field.assign_and_compute(
                    self.question, self.corpus, cache={},
                    session_key=SessionKey("alpha", "s3", "m1"), store=store,
                )
            self.assertTrue(field["signal_paging"]["enabled"])
            self.assertTrue(field["signal_paging"]["fallback"])
            self.assertEqual(field["signal_paging"]["window_kind"], "token")
            self.assertEqual(sum(len(batch) for batch in seen), len(self.corpus))
            self.assertIsNone(store.signal_index(SessionKey("alpha", "s3", "m1")))
        finally:
            store.close()

    def test_sidecar_keeps_assignments_from_earlier_questions(self):
        env = {
            "VALHALLA_DYNAMIC_SIGNAL_PAGING": "1",
            "VALHALLA_SIGNAL_PAGE_SIZE": "1",
            "VALHALLA_SIGNAL_MAX_PAGES": "1",
            "VALHALLA_STRUCTURE_UNIT_TOKENS": "1000",
        }
        store = SessionStore(":memory:")
        key = SessionKey("alpha", "s5", "m1")

        def fake_assign(question, batch):
            return ({unit["id"]: 7.0 for unit in batch}, {"ok": True})

        try:
            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(structure_signal_field.model_binding, "token_count",
                                   self.token_count), \
                 mock.patch.object(structure_signal_field, "status",
                                   side_effect=self._status), \
                 mock.patch.object(SignalStore, "nominate",
                                   side_effect=lambda question, **_kwargs: [0] if "alpha" in question else [1]), \
                 mock.patch.object(structure_signal_field, "_assign_batch",
                                   side_effect=fake_assign), \
                 mock.patch.object(structure_signal_field, "_read_field_answer",
                                   return_value=({}, {"ok": False})):
                structure_signal_field.assign_and_compute(
                    "alpha question", self.corpus, cache={}, session_key=key, store=store,
                )
                structure_signal_field.assign_and_compute(
                    "beta question", self.corpus, cache={}, session_key=key, store=store,
                )
            sidecar = store.signal_index(key)
            self.assertEqual(len(sidecar["assignments"]), 2)
        finally:
            store.close()

    def test_default_full_read_is_unchanged_even_with_a_store(self):
        store = SessionStore(":memory:")
        seen = []

        def fake_assign(question, batch):
            seen.append([unit["id"] for unit in batch])
            return ({unit["id"]: 5.0 for unit in batch}, {"ok": True})

        try:
            with mock.patch.dict(os.environ, {"VALHALLA_DYNAMIC_SIGNAL_PAGING": "0"}, clear=False), \
                 mock.patch.object(structure_signal_field.model_binding, "token_count",
                                   self.token_count), \
                 mock.patch.object(structure_signal_field, "status",
                                   side_effect=self._status), \
                 mock.patch.object(structure_signal_field, "_assign_batch",
                                   side_effect=fake_assign), \
                 mock.patch.object(structure_signal_field, "_read_field_answer",
                                   return_value=({}, {"ok": False})):
                _, field = structure_signal_field.assign_and_compute(
                    self.question, self.corpus, cache={},
                    session_key=SessionKey("alpha", "s1", "m1"), store=store,
                )
            self.assertNotIn("signal_paging", field)
            self.assertEqual(sum(len(batch) for batch in seen), len(self.corpus))
            self.assertIsNone(store.signal_index(SessionKey("alpha", "s1", "m1")))
        finally:
            store.close()

    def test_bound_fate_can_forward_sidecar_arguments(self):
        with mock.patch.object(structure_signal_field, "assign_and_compute",
                               return_value=({}, {})) as assign, \
             mock.patch.object(bound_fate, "score_lines", return_value=({}, [])), \
             mock.patch.object(bound_fate, "status", side_effect=self._status):
            bound_fate.infer_question(
                {"corpus": self.corpus}, self.question,
                session_key="k", store="s",
            )
        self.assertEqual(assign.call_args.kwargs["session_key"], "k")
        self.assertEqual(assign.call_args.kwargs["store"], "s")


if __name__ == "__main__":
    unittest.main()
