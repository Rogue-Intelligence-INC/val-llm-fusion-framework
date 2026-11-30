from __future__ import annotations

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from valhalla_server import dialogue_context


class FakeStore:
    def __init__(self):
        self.data = {}

    def dialogue_context(self, key):
        value = self.data.get(key)
        return value if isinstance(value, dict) else None

    def put_dialogue_context(self, key, state):
        self.data[key] = state


class FakeComplete:
    def __init__(self, topics):
        self.payload = {"topics": topics}

    def __call__(self, messages, **kwargs):
        return SimpleNamespace(text=json.dumps(self.payload))


class BoomComplete:
    def __call__(self, messages, **kwargs):
        raise RuntimeError("bound model unavailable")


class DialogueContextTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        patcher = patch.object(dialogue_context, "_store", return_value=self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.key = "topic-session"

    def _turn(self, label, confidence=0.8):
        question = f"Talk about {label}."
        complete = FakeComplete([{"label": label, "confidence": confidence}])
        token, detected = dialogue_context.begin_turn(self.key, question, complete=complete)
        return dialogue_context.finish_turn(token, self.key, question, f"Answer {label}.", detected)

    def test_repeated_emphasis_becomes_core(self):
        first = self._turn("Helios")
        self.assertEqual(first["core"], [])
        second = self._turn("Helios")
        self.assertEqual([row["label"] for row in second["core"]], ["Helios"])
        self.assertEqual(second["core"][0]["hits"], 2)

    def test_multi_topic_state_and_decay(self):
        self._turn("Helios")
        self._turn("Helios")
        self._turn("Nereid")
        snapshot = dialogue_context.snapshot(self.key)
        labels = {row["label"] for row in snapshot["signal_groups"]}
        self.assertIn("Helios", labels)
        self.assertIn("Nereid", labels)
        for _ in range(6):
            self._turn("Vela")
        snapshot = dialogue_context.snapshot(self.key)
        helios = next(row for row in snapshot["signal_groups"] if row["label"] == "Helios")
        self.assertLess(helios["energy"], dialogue_context.CORE_THRESHOLD)

    def test_current_payload_is_advisory_only(self):
        question = "Talk about Project Helios."
        complete = FakeComplete([{"label": "Helios", "confidence": 0.8}])
        token, detected = dialogue_context.begin_turn(self.key, question, complete=complete)
        payload = dialogue_context.current_payload()
        self.assertIn("active_topic_refs", payload)
        self.assertIn("signal_groups", payload)
        self.assertNotIn("winner", payload)
        self.assertNotIn("answer", payload)
        dialogue_context.finish_turn(token, self.key, question, "OK.", detected)
        self.assertEqual(dialogue_context.current_payload(), {})

    def test_lexical_fallback_keeps_turn_alive(self):
        question = "Project Helios owner?"
        token, detected = dialogue_context.begin_turn(
            self.key, question, complete=BoomComplete(),
        )
        self.assertTrue(detected)
        payload = dialogue_context.finish_turn(token, self.key, question, "OK.", detected)
        self.assertIn("topic-", payload["active_topic_refs"][0])


if __name__ == "__main__":
    unittest.main()
