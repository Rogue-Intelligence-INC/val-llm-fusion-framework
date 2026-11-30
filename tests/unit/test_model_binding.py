import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from valhalla_server import model_binding
from valhalla_server.model_binding import Binding, UnboundModelError, UnsupportedProtocolError


_KEYS = (
    "VALHALLA_MODEL",
    "VALHALLA_MODEL_BASE_URL",
    "VALHALLA_MODEL_PROTOCOL",
    "VALHALLA_MODEL_BINDING",
    "VALHALLA_MODEL_API_KEY",
    "VALHALLA_MODEL_TIMEOUT",
    "VALHALLA_MODEL_RETRIES",
    "VALHALLA_MODEL_PROFILE",
    "VALHALLA_DECODE_HEAD_URL",
    "VALHALLA_DECODE_HEAD_MODEL",
    "VALHALLA_COMPLETION_PORT",
    "VALHALLA_COMPLETION_MODEL",
    "VALHALLA_MISTRAL_URL",
    "VALHALLA_MISTRAL_MODEL",
    "VALHALLA_DECODE_HEAD_HOST",
    "VALHALLA_DECODE_HEAD_PORT",
    "VALHALLA_HEAD_HOST",
    "VALHALLA_HEAD_PORT",
)


class _EnvGuard:
    def __enter__(self):
        self._saved = {key: os.environ[key] for key in _KEYS if key in os.environ}
        for key in _KEYS:
            os.environ.pop(key, None)
        model_binding.unbind()
        return self

    def __exit__(self, *exc):
        model_binding.unbind()
        for key in _KEYS:
            os.environ.pop(key, None)
        os.environ.update(self._saved)


class ModelBindingTests(unittest.TestCase):
    def test_explicit_bind_is_current(self):
        with _EnvGuard():
            bound = model_binding.bind(
                model="mistral-24b-valhalla-q4",
                base_url="http://127.0.0.1:18082/v1",
            )
            self.assertEqual(bound.model, "mistral-24b-valhalla-q4")
            self.assertEqual(bound.base_url, "http://127.0.0.1:18082/v1")
            self.assertEqual(bound.protocol, "openai_compatible")
            self.assertEqual(model_binding.current().model, bound.model)
            self.assertEqual(model_binding.status()["source"], "explicit")

    def test_bind_normalizes_chat_completions_url(self):
        with _EnvGuard():
            bound = model_binding.bind(
                model="mistral-24b-valhalla-q4",
                base_url="http://127.0.0.1:18082/v1/chat/completions",
            )
            self.assertEqual(bound.base_url, "http://127.0.0.1:18082/v1")

    def test_switch_and_unbind(self):
        with _EnvGuard():
            model_binding.bind(model="one", base_url="http://127.0.0.1:18082/v1")
            model_binding.bind(model="two", base_url="http://127.0.0.1:18100/v1")
            self.assertEqual(model_binding.current().model, "two")
            model_binding.unbind()
            with self.assertRaises(UnboundModelError):
                model_binding.current()

    def test_official_env_and_file_and_explicit_win_order(self):
        with _EnvGuard(), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "binding.json"
            path.write_text(json.dumps({
                "model": "from-file",
                "base_url": "http://127.0.0.1:19990/v1",
            }), encoding="utf-8")
            os.environ["VALHALLA_MODEL_BINDING"] = str(path)
            self.assertEqual(model_binding.current().model, "from-file")
            os.environ["VALHALLA_MODEL"] = "from-env"
            os.environ["VALHALLA_MODEL_BASE_URL"] = "http://127.0.0.1:19991/v1"
            self.assertEqual(model_binding.current().model, "from-env")
            self.assertEqual(model_binding.current().source, "VALHALLA_MODEL")
            model_binding.bind(model="from-bind", base_url="http://127.0.0.1:18082/v1")
            self.assertEqual(model_binding.current().model, "from-bind")
            self.assertEqual(model_binding.current().source, "explicit")

    def test_no_implicit_llamacpp_default(self):
        with _EnvGuard(), patch.object(model_binding, "_DEFAULT_FILE", Path("/no/such/model_binding.json")):
            with self.assertRaises(UnboundModelError):
                model_binding.current()

    def test_unsupported_protocol_is_rejected(self):
        with _EnvGuard():
            with self.assertRaises(UnsupportedProtocolError):
                model_binding.bind(
                    model="x",
                    base_url="http://127.0.0.1:1/v1",
                    protocol="native_valhalla_base",
                )

    def test_complete_uses_bound_model_not_vendor_client(self):
        with _EnvGuard():
            model_binding.bind(
                model="mistral-24b-valhalla-q4",
                base_url="http://127.0.0.1:18082/v1",
            )
            captured = {}

            class _Resp:
                status = 200

                def read(self, _n):
                    return json.dumps({
                        "model": "mistral-24b-valhalla-q4",
                        "choices": [{"message": {"content": "{\"decision\":\"complete\"}"}}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                    }).encode()

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            def fake_open(request, timeout=0):
                captured["url"] = request.full_url
                captured["payload"] = json.loads(request.data.decode())
                return _Resp()

            with patch("valhalla_server.model_binding.urlopen", fake_open):
                result = model_binding.complete(
                    [{"role": "user", "content": "hi"}],
                    max_tokens=8,
                )
            self.assertEqual(captured["url"], "http://127.0.0.1:18082/v1/chat/completions")
            self.assertEqual(captured["payload"]["model"], "mistral-24b-valhalla-q4")
            self.assertEqual(result.text, '{"decision":"complete"}')
            self.assertEqual(result.model, "mistral-24b-valhalla-q4")
            self.assertEqual(result.usage["total_tokens"], 5)

    def test_complete_window_hint_and_mark_engine_probe(self):
        with _EnvGuard():
            model_binding.bind(
                model="mistral-24b-valhalla-q4",
                base_url="http://127.0.0.1:18082/v1",
            )

            def fake_open(request, timeout=0):
                raise HTTPError(
                    request.full_url, 400, "Bad Request",
                    hdrs=None,
                    fp=BytesIO(b'{"error":{"message":"n_ctx exceeded"}}'),
                )

            with patch("valhalla_server.model_binding.urlopen", fake_open):
                with self.assertRaises(RuntimeError) as ctx:
                    model_binding.complete([{"role": "user", "content": "x"}])
            self.assertIn("Local judge returned HTTP 400", str(ctx.exception))
            self.assertIn("context-window", str(ctx.exception))
            stamped = model_binding.mark_engine_probe({"fog_decision": {"decision": "emit"}})
            self.assertEqual(stamped["official_model"]["model"], "mistral-24b-valhalla-q4")
            self.assertEqual(stamped["fog_decision"]["decision"], "emit")


    def test_bind_local_requires_explicit_model_and_marks_source_local(self):
        with _EnvGuard():
            with self.assertRaises(UnboundModelError):
                model_binding.bind_local()
            bound = model_binding.bind_local(
                model="mistral-24b-valhalla-q4",
                base_url="http://127.0.0.1:18082/v1",
            )
            self.assertEqual(bound.source, "local")
            self.assertEqual(model_binding.current().model, "mistral-24b-valhalla-q4")
            self.assertEqual(model_binding.current().base_url, "http://127.0.0.1:18082/v1")

    def test_bind_profile_smoke_and_ensure_bound(self):
        with _EnvGuard():
            bound = model_binding.bind_profile("smoke")
            self.assertEqual(bound.model, "qwen2.5-0.5b")
            self.assertEqual(bound.base_url, "http://127.0.0.1:18083/v1")
            self.assertEqual(bound.source, "profile:smoke")
            model_binding.unbind()
            with self.assertRaises(UnboundModelError):
                model_binding.ensure_bound()
            os.environ["VALHALLA_MODEL_PROFILE"] = "smoke"
            ensured = model_binding.ensure_bound()
            self.assertEqual(ensured.model, "qwen2.5-0.5b")
            snap = model_binding.status()
            self.assertFalse(snap["has_api_key"])
            self.assertNotIn("api_key", snap)

    def test_complete_sends_api_key_and_records_finish_reason(self):
        with _EnvGuard():
            model_binding.bind(
                model="qwen2.5-0.5b",
                base_url="http://127.0.0.1:18083/v1",
                api_key="secret-test-key",
            )
            captured = {}

            class _Resp:
                status = 200

                def read(self, _n):
                    return json.dumps({
                        "model": "qwen2.5-0.5b",
                        "choices": [{
                            "message": {"content": "C"},
                            "finish_reason": "stop",
                        }],
                        "usage": {"total_tokens": 4},
                    }).encode()

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            def fake_open(request, timeout=0):
                captured["headers"] = dict(request.headers)
                captured["timeout"] = timeout
                return _Resp()

            with patch("valhalla_server.model_binding.urlopen", fake_open):
                result = model_binding.complete(
                    [{"role": "user", "content": "pick"}],
                    max_tokens=4,
                    timeout=12.0,
                )
            self.assertEqual(captured["headers"].get("Authorization"), "Bearer secret-test-key")
            self.assertEqual(captured["timeout"], 12.0)
            self.assertEqual(result.text, "C")
            self.assertEqual(result.finish_reason, "stop")
            self.assertTrue(model_binding.status()["has_api_key"])
            self.assertNotIn("api_key", model_binding.snapshot())

    def test_list_models_parses_openai_shape(self):
        with _EnvGuard():
            model_binding.bind(model="qwen2.5-0.5b", base_url="http://127.0.0.1:18083/v1")

            class _Resp:
                status = 200

                def read(self, _n):
                    return json.dumps({
                        "object": "list",
                        "data": [{"id": "qwen2.5-0.5b", "object": "model"}],
                    }).encode()

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            with patch("valhalla_server.model_binding.urlopen", lambda *a, **k: _Resp()):
                models = model_binding.list_models()
            self.assertEqual(models[0]["id"], "qwen2.5-0.5b")

if __name__ == "__main__":
    unittest.main()
