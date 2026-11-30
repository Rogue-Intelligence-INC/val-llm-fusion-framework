"""End-to-end HTTP tests of the official gateway (no GPU, no vault engine)."""
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from valhalla_server import app, bound_fate, internal, model_binding, pipeline
from valhalla_server.sessions import SessionKey, SessionStore
from valhalla_server.tenancy import Gate, KeyStore, RateLimiter

# Incoming "model" on evidence is a workspace label, not a vault model id.
MODEL = "workspace"
BOUND_MODEL = "mistral-24b-valhalla-q4"
BOUND_URL = "http://127.0.0.1:18082/v1"


def _incubate(lines):
    return {"corpus": list(lines), "probe_backend": "bound_model"}


def _infer_question(session, question, **_kwargs):
    row = {
        "fog_decision": {"decision": "withhold", "reason": "bound_model_no_scores"},
        "fate_grasp": {
            "candidate_indices": [],
            "candidate_scores": [],
            "alg_delta_rel": 0.01,
            "alg_delta_rel_source": "official_bound_model_margin_floor",
            "probe_backend": "bound_model",
        },
        "retrieval_corpus_idx": None,
        "probe_backend": "bound_model",
        "model_binding": model_binding.status(optional=True),
    }
    returned = {"corpus": list(session.get("corpus") or []), "probe_backend": "bound_model"}
    return row, returned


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
        model_binding.unbind()
        model_binding.bind_local(model=BOUND_MODEL, base_url=BOUND_URL)
        folder = root / "model"
        folder.mkdir()
        self.materialize = mock.Mock(side_effect=lambda m: folder)
        self.start = mock.Mock(return_value=True)
        self.infer = mock.Mock(side_effect=AssertionError("internal.infer must not be called"))
        self.patches = [
            mock.patch.object(pipeline, "model_row", lambda m: {"id": m, "endpoint": f"/v1/models/{m}"}
                              if m == MODEL else (_ for _ in ()).throw(KeyError(m))),
            mock.patch.object(app, "_materialize", self.materialize),
            mock.patch.object(internal, "start", self.start),
            mock.patch.object(internal, "infer", self.infer),
            mock.patch.object(bound_fate, "incubate", side_effect=_incubate),
            mock.patch.object(bound_fate, "infer_question", side_effect=_infer_question),
            # v4: no Writer emitter; LLM process is a signal step only.
            mock.patch("valhalla_server.evidence.process_question_with_llm", return_value={"ok": False}),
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
        model_binding.unbind()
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

    def models(self, key=None, **extra):
        headers = extra.pop("_headers", None)
        return self.call("GET", "/v1/models", key=key, headers=headers)

    def ping(self, key=None, **extra):
        # Authenticated official POST that still returns 200 and is charged.
        headers = extra.pop("_headers", None)
        return self.call("POST", "/v1/evidence/session", {"session_id": "default"},
                         key=key, headers=headers)

    def evidence_activate(self, key, text, session_id="default", **extra):
        headers = extra.pop("_headers", None)
        body = {"session_id": session_id, "title": "Doc", "version": "v1", "text": text}
        body.update(extra)
        return self.call("POST", "/v1/evidence/activate", body, key=key, headers=headers)

    def test_open_mode_chat_and_infer_refuse_without_engine(self):
        status, body, _ = self.call("POST", "/v1/chat/completions",
                                    {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 409)
        self.assertIn("bound model", body["error"].lower())
        status, body, _ = self.call("POST", "/v1/infer", {"questions": []})
        self.assertEqual(status, 409)
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()

    def test_evidence_revision_is_atomic_and_tenant_scoped(self):
        key = self.keys.add_key("reviewer")
        other_key = self.keys.add_key("other")
        source = {"session_id": "docs", "model": MODEL, "title": "Release note",
                  "version": "v1", "text": "The approved firmware version is FW-101."}
        status, activated, _ = self.call("POST", "/v1/evidence/activate", source, key)
        self.assertEqual(status, 200, activated)
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        with mock.patch.object(bound_fate, "incubate", return_value={"corpus": ["other text"]}):
            status, _, _ = self.call("POST", "/v1/evidence/activate", dict(source, version="v2"), key)
        self.assertEqual(status, 503)
        body = {"session_id": "docs", "model": MODEL, "question": "Which firmware is approved?"}
        status, current, _ = self.call("POST", "/v1/evidence/session", body, key)
        self.assertEqual(status, 200)
        self.assertEqual(current["document"], activated["document"])
        status, other, _ = self.call("POST", "/v1/evidence/ask", body, other_key)
        self.assertEqual(status, 200)
        self.assertEqual(other["reason"], "no_document")
        self.assertIsNone(other["citation"])
        self.assertIsNone(other["document"])

    def test_evidence_withholds_unmatched_answer_instead_of_attaching_a_citation(self):
        source = {"session_id": "docs", "title": "Release note", "version": "v1",
                  "text": "The approved firmware version is FW-101."}
        status, _, _ = self.call("POST", "/v1/evidence/activate", source)
        self.assertEqual(status, 200)
        with mock.patch("valhalla_server.fate_coverage._joint_includes_for_verify", return_value=(None, {}, None)), \
             mock.patch("valhalla_server.evidence.local_answer") as writer:
            status, refused, _ = self.call("POST", "/v1/evidence/ask", {
                "session_id": "docs", "question": "Which firmware is approved?"})
        writer.assert_not_called()
        self.assertEqual(status, 200, refused)
        self.assertEqual(refused["decision"], "abstain")
        self.assertIn(refused["reason"], {
            "no_fate_response", "one_or_more_facets_unverified", "no_authorized_evidence",
            "fate_integrated_abstain",
        })
        self.assertEqual(refused["fate_coverage"]["facets"][0]["reason"], "no_fate_response")
        self.assertIsNone(refused["citation"])
        self.assertEqual((refused.get("model_binding") or {}).get("model"), BOUND_MODEL)
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()

    def test_internal_field_and_chat_policies_are_refused_on_disabled_chat_route(self):
        for extra in ({"answer_policy": "internal_field"}, {"answer_policy": "strict"},
                      {"answer_policy": "field_grasp"}, {}):
            s, b, _ = self.call("POST", "/v1/chat/completions",
                                {"model": MODEL, "messages": [{"role": "user", "content": "question"}], **extra})
            self.assertEqual(s, 409, b)
        # Invalid policy never reached the old engine either; the route is now closed first.
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()

    def test_media_routes_refuse_without_starting_engine(self):
        s, b, _ = self.call("POST", "/v1/media/ask", {"model": MODEL, "question": "q",
                                                      "answer_policy": "internal_field"})
        self.assertEqual(s, 409, b)
        s, b, _ = self.call("POST", "/v1/media/ingest", {"model": MODEL, "items": [{"text": "caption"}]})
        self.assertEqual(s, 409, b)
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()

    def test_two_tenants_never_share_an_evidence_session(self):
        ka = self.keys.add_key("alpha")
        kb = self.keys.add_key("beta")
        s, body, _ = self.evidence_activate(ka, "alpha fact: vault code is 1234")
        self.assertEqual(s, 200, body)
        s, body, _ = self.evidence_activate(kb, "beta fact: vault code is 9999")
        self.assertEqual(s, 200, body)
        alpha = self.store.session(SessionKey("alpha", "default", "evidence/" + MODEL))
        beta = self.store.session(SessionKey("beta", "default", "evidence/" + MODEL))
        self.assertIsNotNone(alpha)
        self.assertIsNotNone(beta)
        self.assertIn("1234", json.dumps(alpha))
        self.assertNotIn("1234", json.dumps(beta))
        s, body, _ = self.call("GET", "/v1/sessions", key=kb)
        self.assertEqual([r["session_id"] for r in body["data"]], ["default"])
        self.assertEqual(body["tenant"], "beta")
        self.materialize.assert_not_called()
        self.start.assert_not_called()

    def test_session_id_header_and_body(self):
        ka = self.keys.add_key("alpha")
        self.assertEqual(self.evidence_activate(ka, "ctx", session_id="s1")[0], 200)
        self.assertEqual(self.evidence_activate(ka, "ctx", session_id="s2")[0], 200)
        ev = "evidence/" + MODEL
        self.assertIsNotNone(self.store.session(SessionKey("alpha", "s1", ev)))
        self.assertIsNotNone(self.store.session(SessionKey("alpha", "s2", ev)))
        self.assertIsNone(self.store.session(SessionKey("alpha", "default", ev)))
        s, body, _ = self.call("POST", "/v1/evidence/activate",
                               {"session_id": "../evil", "title": "Doc", "version": "v1", "text": "x"}, key=ka)
        self.assertEqual(s, 400)
        s, body, _ = self.call("POST", "/v1/sessions/delete", {"session_id": "s1"}, key=ka)
        self.assertEqual((s, body["deleted"]), (200, 1))
        self.assertIsNone(self.store.session(SessionKey("alpha", "s1", ev)))

    def test_sessions_survive_restart(self):
        ka = self.keys.add_key("alpha")
        self.assertEqual(self.evidence_activate(ka, "persist me")[0], 200)
        self.store.close()
        self.store = SessionStore(self.session_db)
        internal.configure_store(self.store)
        ev = "evidence/" + MODEL
        restored = self.store.session(SessionKey("alpha", "default", ev))
        self.assertIsNotNone(restored)
        self.assertIn("persist me", json.dumps(restored))
        s, body, _ = self.call("POST", "/v1/evidence/session", {"session_id": "default"}, key=ka)
        self.assertEqual(s, 200, body)
        self.assertIsNotNone(body.get("document"))

    def test_auth_401_403_and_usage(self):
        ka = self.keys.add_key("alpha")
        msgs = {"model": MODEL, "messages": [{"role": "user", "content": "hello world"}]}
        self.assertEqual(self.call("POST", "/v1/chat/completions", msgs)[0], 401)
        self.assertEqual(self.call("POST", "/v1/chat/completions", msgs, key="vls_wrong")[0], 401)
        self.assertEqual(self.call("GET", "/v1/models")[0], 401)
        self.assertEqual(self.call("GET", "/health")[0], 200)
        self.assertEqual(self.call("POST", "/v1/infer", {"questions": []}, key=ka)[0], 403)
        self.assertEqual(self.call("POST", "/v1/pipeline", {}, key=ka)[0], 403)
        self.assertEqual(self.call("GET", "/v1/runtime", key=ka)[0], 403)
        s, body, _ = self.ping(ka)
        self.assertEqual(s, 200)
        s, usage, _ = self.call("GET", "/v1/usage", key=ka)
        self.assertEqual(s, 200)
        self.assertEqual(usage["usage"]["requests"], 1)
        # Chat no longer records engine tokens; official usage is request-counted.
        self.assertGreaterEqual(usage["usage"]["tokens"], 0)
        self.materialize.assert_not_called()
        self.start.assert_not_called()

    def test_quota_429(self):
        ka = self.keys.add_key("alpha", quota_requests=2)
        self.assertEqual(self.ping(ka)[0], 200)
        self.assertEqual(self.ping(ka)[0], 200)
        s, body, _ = self.ping(ka)
        self.assertEqual(s, 429)
        self.assertIn("requests", body["error"])

    def test_rate_limit_429_with_retry_after(self):
        ka = self.keys.add_key("alpha", rate_per_min=1, burst=1)
        self.assertEqual(self.ping(ka)[0], 200)
        s, body, headers = self.ping(ka)
        self.assertEqual(s, 429)
        self.assertGreaterEqual(int(headers.get("Retry-After", "0")), 1)

    def test_legacy_key_is_admin_default_tenant(self):
        self.gate.legacy_key = "op-secret"
        self.assertEqual(self.models()[0], 401)
        s, body, _ = self.call("GET", "/v1/sessions", key="op-secret")
        self.assertEqual(s, 200)
        self.assertEqual(body["tenant"], "default")
        self.assertNotEqual(self.call("GET", "/v1/runtime", key="op-secret")[0], 403)

    def test_disabled_chat_is_409_even_for_unknown_model(self):
        s, body, _ = self.call("POST", "/v1/chat/completions",
                               {"model": "nope", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(s, 409, body)
        self.materialize.assert_not_called()
        self.start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
