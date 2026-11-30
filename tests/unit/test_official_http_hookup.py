"""Official HTTP/product routes must reuse the local official 24B hookup."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from valhalla_server import app, bound_fate, evidence, internal, model_binding, runtime
from valhalla_server.model_binding import Binding, UnboundModelError
from valhalla_server.sessions import SessionStore
from valhalla_server.tenancy import Gate, KeyStore, RateLimiter


def _fake_incubate(lines):
    return {"corpus": list(lines), "probe_backend": "bound_model"}


def _fake_infer_question(session, question, **_kwargs):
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


class OfficialHttpHookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = SessionStore(root / "sessions.db")
        internal.configure_store(self.store)
        self.keys = KeyStore(root / "tenancy.db")
        self.gate = Gate(self.keys, legacy_key="", limiter=RateLimiter(6000, 1000))
        app.configure_gate(self.gate)
        model_binding.unbind()
        self.materialize = mock.Mock(side_effect=AssertionError("_materialize must not be called"))
        self.start = mock.Mock(side_effect=AssertionError("internal.start must not be called"))
        self.infer = mock.Mock(side_effect=AssertionError("internal.infer must not be called"))
        self.patches = [
            mock.patch("valhalla_server.app._materialize", self.materialize),
            mock.patch.object(internal, "start", self.start),
            mock.patch.object(internal, "infer", self.infer),
            mock.patch.object(bound_fate, "incubate", side_effect=_fake_incubate),
            mock.patch.object(bound_fate, "infer_question", side_effect=_fake_infer_question),
            # v4: no Writer emitter / no run_choice_probe; LLM process is a signal step only.
            mock.patch("valhalla_server.evidence.process_question_with_llm", return_value={"ok": False}),
            mock.patch("valhalla_server.evidence.local_answer", return_value={"decision": "abstain", "answer": "", "sources": []}),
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

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as err:
            raw = err.read()
            return err.code, (json.loads(raw) if raw.startswith(b"{") else {"raw": raw.decode("utf-8", "replace")})

    def bind(self):
        model_binding.bind_local(
            model="mistral-24b-valhalla-q4",
            base_url="http://127.0.0.1:18082/v1",
        )

    def test_unbound_http_evidence_refuses_without_materialize(self):
        status, body = self.call("POST", "/v1/evidence/activate", {
            "title": "Doc", "version": "v1", "text": "A line of evidence.",
        })
        self.assertEqual(status, 409, body)
        self.assertIn("bound", (body.get("error") or "").lower())
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()

    def test_unbound_inprocess_evidence_refuses(self):
        from valhalla_server.sessions import SessionKey
        key = evidence.workspace_key("local", "s1", "workspace")
        document = evidence.parse_document({"title": "Doc", "version": "v1", "text": "A line."})
        with self.assertRaises(UnboundModelError):
            evidence.activate(key, None, document)
        self.infer.assert_not_called()

    def test_bound_http_evidence_does_not_materialize_or_start_engine(self):
        self.bind()
        status, body = self.call("POST", "/v1/evidence/activate", {
            "session_id": "hookup",
            "title": "Doc",
            "version": "v1",
            "text": "The approved probe is PR-318.",
        })
        self.assertEqual(status, 200, body)
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()
        status, asked = self.call("POST", "/v1/evidence/ask", {
            "session_id": "hookup",
            "question": "Which probe is approved?",
        })
        self.assertEqual(status, 200, asked)
        self.assertEqual(asked.get("probe_backend"), "bound_model")
        self.assertEqual((asked.get("model_binding") or {}).get("model"), "mistral-24b-valhalla-q4")
        self.assertEqual((asked.get("model_binding") or {}).get("base_url"), "http://127.0.0.1:18082/v1")
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()

    def test_infer_pipeline_chat_media_refuse_without_starting_engine(self):
        self.bind()
        for path, body in [
            ("/v1/infer", {"questions": []}),
            ("/v1/chat/completions", {"model": "unified-core-v1", "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/media/ingest", {"model": "unified-core-v1", "items": [{"text": "caption"}]}),
            ("/v1/media/ask", {"model": "unified-core-v1", "question": "what?"}),
        ]:
            status, payload = self.call("POST", path, body)
            self.assertEqual(status, 409, (path, payload))
            self.assertIn("bound model", (payload.get("error") or "").lower())
        status, payload = self.call("POST", "/v1/pipeline", {})
        self.assertIn(status, {400, 409})
        self.materialize.assert_not_called()
        self.start.assert_not_called()
        self.infer.assert_not_called()

    def test_pipeline_omitted_model_id_is_not_unified_core(self):
        # Admin-only when keys exist; in open mode it should still refuse the
        # old official default rather than start unified-core-v1.
        status, payload = self.call("POST", "/v1/pipeline", {"base_model": "x"})
        self.assertEqual(status, 400, payload)
        self.assertIn("model_id", (payload.get("error") or ""))
        self.assertIn("unified-core-v1", (payload.get("error") or ""))
        self.materialize.assert_not_called()
        self.start.assert_not_called()

    def test_serve_does_not_purge_default_or_old_isolated_cache(self):
        default = Path(__file__).resolve().parents[2] / "runtime" / ".cache"
        old = Path(__file__).resolve().parents[2] / "output" / "eval-boost-p0p1-20261126" / "isolated-cache"
        self.assertTrue(runtime.cache_purge_blocked(default))
        self.assertTrue(runtime.cache_purge_blocked(old))
        # Never call serve(). Exercise the same purge helper serve() uses.
        report = runtime.purge_stale_cache(default)
        self.assertTrue(report.get("skipped"))
        self.assertEqual(report.get("reason"), "protected_product_cache")
        self.assertEqual(report.get("files"), 0)
        self.assertEqual(report.get("dirs"), 0)
        report = runtime.purge_stale_cache(old)
        self.assertTrue(report.get("skipped"))
        self.assertEqual(report.get("files"), 0)
        self.assertEqual(report.get("dirs"), 0)



if __name__ == "__main__":
    unittest.main()
