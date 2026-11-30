import unittest

from valhalla_server.fate_feedback import _capture, run
from valhalla_server.sessions import SessionKey, SessionStore


class FateFeedbackTests(unittest.TestCase):
    corpus = ["Primary original", "Complementary original"]
    verification = {"decision": "answer", "sources": [0, 1], "facets": [
        {"question": "What is the primary fact?", "source_index": 0},
        {"question": "What is the complementary fact?", "source_index": 1},
    ]}

    @staticmethod
    def probe(state, _question, additions):
        corpus = [*state["corpus"], *additions]
        fragments = [*state.get("fragments", [])]
        if additions:
            index = len(corpus) - 1
            fragments.append({"line_start": index, "line_end": index,
                              "id": f"seg_{index}", "patch_vector": [1.0]})
        grasp = {"candidate_indices": [0, 1], "candidate_scores": [1., 2.] if fragments else [2., 1.],
                 "selected_fragments": [item["id"] for item in fragments], "fragment_scores": [.5] * len(fragments)}
        return {"fate_grasp": grasp}, {"corpus": corpus, "fragments": fragments}

    def turn(self, state, enabled=True, revision="r1", verification=None):
        seen = []

        def answer(question, _primary, sources):
            seen.append((question, sources))
            return {"decision": "complete", "answer": "An unsupported model claim", "sources": [999]}

        original = {"corpus": list(self.corpus)}
        trace, checkpoint = run(verification or self.verification, original, self.corpus, "Report both facts",
                                revision, state, enabled, self.probe, answer)
        self.assertEqual(original["corpus"], self.corpus)
        return trace, checkpoint, seen

    def test_feedback_expands_original_context_and_deduplicates_its_signal(self):
        first, state, _ = self.turn({})
        second, next_state, calls = self.turn(state)
        self.assertEqual(first["context_sources"], [0])
        self.assertEqual(first["capture"]["status"], "captured")
        self.assertEqual(second["context_sources"], [0, 1])
        self.assertEqual(second["capture"]["status"], "duplicate")
        self.assertEqual(second["capture"]["signal_id"], first["capture"]["signal_id"])
        self.assertNotEqual(state["events"][0]["event_id"], next_state["events"][1]["event_id"])
        self.assertEqual([source["text"] for source in calls[0][1]], self.corpus)

    def test_disabled_or_new_revision_never_replays_model_reply(self):
        _, state, _ = self.turn({})
        for enabled, revision in ((False, "r1"), (True, "r2")):
            trace, _, _ = self.turn(state, enabled, revision)
            self.assertEqual(trace["recovered_events"], [])
            self.assertEqual(trace["context_sources"], [0])

    def test_local_abstention_does_not_call_model(self):
        trace, checkpoint, calls = self.turn({}, verification={"decision": "abstain"})
        self.assertEqual(trace["status"], "not_called")
        self.assertIsNone(checkpoint)
        self.assertEqual(calls, [])

    def test_native_patch_outside_top_window_is_still_captured(self):
        state = {"fragments": [{"line_start": 2, "line_end": 2, "id": "seg_2", "patch_vector": [1.0]}]}
        signal = _capture({"fate_grasp": {}}, state, 2)
        self.assertEqual(signal["fragment_id"], "seg_2")
        self.assertIsNone(signal["activation"])
        self.assertFalse(signal["selected_in_native_window"])

    def test_document_reactivation_rejects_stale_feedback_checkpoint(self):
        store = SessionStore(":memory:")
        self.addCleanup(store.close)
        key = SessionKey("tenant", "chat", "model")
        engine, doc = {"corpus": self.corpus}, {"revision_id": "r1"}
        store.put_document(key, engine, doc)
        before = store.session(key)
        store.put_document(key, engine, doc)
        self.assertFalse(store.put_feedback(key, before, {"revision_id": "r1", "events": []}))
        self.assertNotIn("feedback", store.session(key))
