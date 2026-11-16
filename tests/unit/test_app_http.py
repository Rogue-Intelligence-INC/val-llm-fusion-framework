"""End-to-end HTTP tests of the gateway with a mocked engine (no GPU)."""
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from tests.unit._helpers import FakeEngine
from valhalla_server import app, internal, pipeline
from valhalla_server.sessions import SessionKey, SessionStore
from valhalla_server.tenancy import Gate, KeyStore, RateLimiter

MODEL = "unified-core-v1"


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.session_db = root / "sessions.db"
        self.keys = KeyStore(root / "tenancy.db")
        self.store = SessionStore(self.session_db)
        internal.configure_store(self.store)
        self.gate = Gate(self.keys, legacy_key="", limiter=RateLimiter(6000, 1000))
        app.configure_gate(self.gate)
        self.engine = FakeEngine()
        folder = root / "model"
        folder.mkdir()
        self.patches = [
            mock.patch.object(pipeline, "model_row", lambda m: {"id": m, "endpoint": f"/v1/models/{m}"}
                              if m == MODEL else (_ for _ in ()).throw(KeyError(m))),
            mock.patch.object(app, "_materialize", lambda m: folder),
            mock.patch.object(internal, "start", lambda d: True),
            mock.patch.object(internal, "infer", self.engine),
        ]
        for p in self.patches:
            p.start()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        for p in self.patches:
            p.stop()
        internal.configure_store(None)
        app.configure_gate(None)
        self.store.close()
        self.keys.close()
        self.tmp.cleanup()

    def call(self, method, path, body=None, key=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read()), dict(resp.headers)
        except urllib.error.HTTPError as err:
            raw = err.read()
            return err.code, (json.loads(raw) if raw.startswith(b"{") else {}), dict(err.headers)

    def chat(self, key, messages, **extra):
        headers = extra.pop("_headers", None)
        return self.call("POST", "/v1/chat/completions", {"model": MODEL, "messages": messages, **extra},
                         key=key, headers=headers)

    def test_open_mode_keeps_old_behaviour(self):
        status, body, _ = self.call("POST", "/v1/chat/completions",
                                    {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "chat.completion")
        self.assertIn("usage", body)
        self.assertEqual(body["valhalla"]["tenant"], "default")
        self.assertEqual(body["valhalla"]["session_id"], "default")
        self.assertIsNotNone(self.store.session(SessionKey("default", "default", MODEL)))

    def test_two_tenants_never_share_a_session(self):
        ka = self.keys.add_key("alpha")
        kb = self.keys.add_key("beta")
        hist_a = [{"role": "user", "content": "alpha fact: vault code is 1234"},
                  {"role": "user", "content": "what is the code?"}]
        s, body, _ = self.chat(ka, hist_a)
        self.assertEqual(s, 200, body)
        self.assertNotIn("session", self.engine.calls[-1])  # fresh session for alpha
        # beta, same default session id, different history -> must not get alpha's session
        s, body, _ = self.chat(kb, [{"role": "user", "content": "what is the code?"}])
        self.assertEqual(s, 200, body)
        self.assertNotIn("session", self.engine.calls[-1])
        self.assertEqual(body["valhalla"]["tenant"], "beta")
        # alpha's second turn reuses alpha's session and only sends the delta
        hist_a2 = hist_a + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "again?"}]
        s, body, _ = self.chat(ka, hist_a2)
        self.assertEqual(s, 200, body)
        last = self.engine.calls[-1]
        self.assertIn("session", last)
        self.assertIn("alpha fact: vault code is 1234", last["session"]["corpus"])
        self.assertEqual(last["context"], ["what is the code?", "x"])
        beta = self.store.session(SessionKey("beta", "default", MODEL))
        self.assertNotIn("alpha fact: vault code is 1234", json.dumps(beta))
        # sessions listing is tenant-scoped
        s, body, _ = self.call("GET", "/v1/sessions", key=kb)
        self.assertEqual([r["session_id"] for r in body["data"]], ["default"])
        self.assertEqual(body["tenant"], "beta")

    def test_session_id_header_and_body(self):
        ka = self.keys.add_key("alpha")
        msgs = [{"role": "user", "content": "ctx"}, {"role": "user", "content": "q"}]
        self.assertEqual(self.chat(ka, msgs, _headers={"X-Session-Id": "s1"})[0], 200)
        self.assertEqual(self.chat(ka, msgs, session_id="s2")[0], 200)
        self.assertIsNotNone(self.store.session(SessionKey("alpha", "s1", MODEL)))
        self.assertIsNotNone(self.store.session(SessionKey("alpha", "s2", MODEL)))
        self.assertIsNone(self.store.session(SessionKey("alpha", "default", MODEL)))
        s, body, _ = self.chat(ka, msgs, session_id="../evil")
        self.assertEqual(s, 400)
        s, body, _ = self.call("POST", "/v1/sessions/delete", {"session_id": "s1"}, key=ka)
        self.assertEqual((s, body["deleted"]), (200, 1))
        self.assertIsNone(self.store.session(SessionKey("alpha", "s1", MODEL)))

    def test_sessions_survive_restart(self):
        ka = self.keys.add_key("alpha")
        hist = [{"role": "user", "content": "persist me"}, {"role": "user", "content": "q"}]
        self.assertEqual(self.chat(ka, hist)[0], 200)
        # simulate a restart: new store object on the same sqlite file
        self.store.close()
        self.store = SessionStore(self.session_db)
        internal.configure_store(self.store)
        hist2 = hist + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]
        self.assertEqual(self.chat(ka, hist2)[0], 200)
        last = self.engine.calls[-1]
        self.assertIn("session", last)
        self.assertIn("persist me", last["session"]["corpus"])

    def test_auth_401_403_and_usage(self):
        ka = self.keys.add_key("alpha")
        msgs = [{"role": "user", "content": "hello world"}]
        self.assertEqual(self.chat(None, msgs)[0], 401)
        self.assertEqual(self.chat("vls_wrong", msgs)[0], 401)
        self.assertEqual(self.call("GET", "/v1/models")[0], 401)
        self.assertEqual(self.call("GET", "/health")[0], 200)
        # tenants cannot reach operator endpoints (raw engine / builds)
        self.assertEqual(self.call("POST", "/v1/infer", {"questions": []}, key=ka)[0], 403)
        self.assertEqual(self.call("POST", "/v1/pipeline", {}, key=ka)[0], 403)
        self.assertEqual(self.call("GET", "/v1/runtime", key=ka)[0], 403)
        s, body, _ = self.chat(ka, msgs)
        self.assertEqual(s, 200)
        s, usage, _ = self.call("GET", "/v1/usage", key=ka)
        self.assertEqual(s, 200)
        self.assertEqual(usage["usage"]["requests"], 1)
        self.assertEqual(usage["usage"]["tokens"], body["usage"]["total_tokens"])

    def test_quota_429(self):
        ka = self.keys.add_key("alpha", quota_requests=2)
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(self.chat(ka, msgs)[0], 200)
        self.assertEqual(self.chat(ka, msgs)[0], 200)
        s, body, _ = self.chat(ka, msgs)
        self.assertEqual(s, 429)
        self.assertIn("requests", body["error"])

    def test_rate_limit_429_with_retry_after(self):
        ka = self.keys.add_key("alpha", rate_per_min=1, burst=1)
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(self.chat(ka, msgs)[0], 200)
        s, body, headers = self.chat(ka, msgs)
        self.assertEqual(s, 429)
        self.assertGreaterEqual(int(headers.get("Retry-After", "0")), 1)

    def test_legacy_key_is_admin_default_tenant(self):
        self.gate.legacy_key = "op-secret"
        self.assertEqual(self.chat(None, [{"role": "user", "content": "x"}])[0], 401)
        s, body, _ = self.chat("op-secret", [{"role": "user", "content": "x"}])
        self.assertEqual(s, 200)
        self.assertEqual(body["valhalla"]["tenant"], "default")
        self.assertNotEqual(self.call("GET", "/v1/runtime", key="op-secret")[0], 403)

    def test_media_ingest_is_tenant_scoped(self):
        ka = self.keys.add_key("alpha")
        kb = self.keys.add_key("beta")
        s, body, _ = self.call("POST", "/v1/media/ingest",
                               {"model": MODEL, "items": [{"text": "alpha caption"}]}, key=ka)
        self.assertEqual(s, 200, body)
        self.assertEqual(len(self.store.media(SessionKey("alpha", "default", MODEL))), 1)
        self.assertEqual(self.store.media(SessionKey("beta", "default", MODEL)), [])
        s, body, _ = self.call("POST", "/v1/media/ask", {"model": MODEL, "question": "what?"}, key=kb)
        self.assertEqual(s, 200, body)
        self.assertNotIn("session", self.engine.calls[-1])

    def test_unknown_model_404(self):
        s, _, _ = self.call("POST", "/v1/chat/completions",
                            {"model": "nope", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(s, 404)


if __name__ == "__main__":
    unittest.main()
