import tempfile
import threading
import unittest
from pathlib import Path

from tests.unit import _helpers  # noqa: F401
from valhalla_server.sessions import SessionKey, SessionStore, as_key, valid_session_id


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "sessions.db"
        self.store = SessionStore(self.db)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_tenants_are_isolated_even_with_same_session_id(self):
        a = SessionKey("alpha", "default", "m1")
        b = SessionKey("beta", "default", "m1")
        self.store.put_session(a, {"corpus": ["alpha secret"]})
        self.store.put_corpus(a, ["alpha secret"])
        self.assertIsNone(self.store.session(b))
        self.assertEqual(self.store.corpus(b), [])
        self.store.put_session(b, {"corpus": ["beta"]})
        self.assertEqual(self.store.session(a), {"corpus": ["alpha secret"]})
        self.assertEqual([r["session_id"] for r in self.store.list("alpha")], ["default"])
        self.assertEqual(len(self.store.list("beta")), 1)

    def test_session_ids_and_models_are_separate(self):
        self.store.put_session(SessionKey("t", "s1", "m"), {"x": 1})
        self.assertIsNone(self.store.session(SessionKey("t", "s2", "m")))
        self.assertIsNone(self.store.session(SessionKey("t", "s1", "other")))

    def test_persists_across_restart(self):
        k = SessionKey("alpha", "chat-1", "m1")
        self.store.put_session(k, {"snapshot": {"fragments": [1, 2]}})
        self.store.put_corpus(k, ["l1", "l2"])
        self.store.put_media(k, [{"line_index": 0}])
        self.store.close()
        reopened = SessionStore(self.db)
        try:
            self.assertEqual(reopened.session(k), {"snapshot": {"fragments": [1, 2]}})
            self.assertEqual(reopened.corpus(k), ["l1", "l2"])
            self.assertEqual(reopened.media(k), [{"line_index": 0}])
        finally:
            reopened.close()
        self.store = SessionStore(self.db)

    def test_drop_keeps_media_like_before(self):
        k = SessionKey("t", "s", "m")
        self.store.put_session(k, {"a": 1})
        self.store.put_corpus(k, ["x"])
        self.store.put_media(k, [{"m": 1}])
        self.store.drop(k)
        self.assertIsNone(self.store.session(k))
        self.assertEqual(self.store.corpus(k), [])
        self.assertEqual(self.store.media(k), [{"m": 1}])
        self.assertEqual(self.store.delete_tenant_session("t", "s"), 1)
        self.assertEqual(self.store.media(k), [])

    def test_legacy_string_key_maps_to_default(self):
        self.assertEqual(as_key("m1"), SessionKey("default", "default", "m1"))

    def test_session_id_validation(self):
        self.assertTrue(valid_session_id("chat-1.a:b_c"))
        for bad in ("", "../x", "a b", "x" * 200, None, 5, "-lead"):
            self.assertFalse(valid_session_id(bad), bad)

    def test_concurrent_writes_are_safe(self):
        def worker(n):
            for i in range(50):
                k = SessionKey(f"t{n}", "s", "m")
                self.store.put_session(k, {"i": i})
                self.store.session(k)
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for n in range(8):
            self.assertEqual(self.store.session(SessionKey(f"t{n}", "s", "m")), {"i": 49})
        self.assertIs(self.store.lock_for(SessionKey("a", "b", "c")),
                      self.store.lock_for(("a", "b", "c")))


if __name__ == "__main__":
    unittest.main()
