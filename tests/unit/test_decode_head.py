import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from io import BytesIO

from valhalla_server import decode_head


_KEYS = (
    "VALHALLA_DECODE_HEAD",
    "VALHALLA_DECODE_HEAD_URL",
    "VALHALLA_DECODE_HEAD_HOST",
    "VALHALLA_DECODE_HEAD_PORT",
    "VALHALLA_DECODE_HEAD_MODEL",
    "VALHALLA_DECODE_HEAD_CONFIG",
    "VALHALLA_COMPLETION_PORT",
    "VALHALLA_COMPLETION_MODEL",
    "VALHALLA_HEAD_HOST",
    "VALHALLA_HEAD_PORT",
    "VALHALLA_MISTRAL_URL",
    "VALHALLA_MISTRAL_MODEL",
)


class _EnvGuard:
    def __enter__(self):
        self._saved = {key: os.environ[key] for key in _KEYS if key in os.environ}
        for key in _KEYS:
            os.environ.pop(key, None)
        return self

    def __exit__(self, *exc):
        for key in _KEYS:
            os.environ.pop(key, None)
        os.environ.update(self._saved)


class DecodeHeadSettingsTests(unittest.TestCase):
    def test_defaults_are_legacy_18080(self):
        with _EnvGuard(), patch.object(decode_head, "_DEFAULT_CONFIG", Path("/no/such/decode_head.active.json")):
            cfg = decode_head.settings()
        self.assertTrue(cfg["enabled"])
        self.assertEqual(cfg["url"], "http://127.0.0.1:18080/v1/chat/completions")
        self.assertEqual(cfg["port"], 18080)
        self.assertEqual(cfg["model"], "mistral-24b")
        self.assertEqual(cfg["source"]["url"], "default")

    def test_unified_url_and_model_win(self):
        with _EnvGuard():
            os.environ["VALHALLA_DECODE_HEAD_URL"] = "http://127.0.0.1:18082/v1/chat/completions"
            os.environ["VALHALLA_DECODE_HEAD_MODEL"] = "mistral-24b-valhalla-q4"
            os.environ["VALHALLA_COMPLETION_PORT"] = "18080"
            os.environ["VALHALLA_MISTRAL_URL"] = "http://127.0.0.1:19999/v1/chat/completions"
            cfg = decode_head.settings()
        self.assertEqual(cfg["url"], "http://127.0.0.1:18082/v1/chat/completions")
        self.assertEqual(cfg["port"], 18082)
        self.assertEqual(cfg["model"], "mistral-24b-valhalla-q4")
        self.assertEqual(cfg["source"]["url"], "VALHALLA_DECODE_HEAD_URL")
        self.assertEqual(cfg["source"]["model"], "VALHALLA_DECODE_HEAD_MODEL")

    def test_completion_port_beats_mistral_url(self):
        with _EnvGuard(), patch.object(decode_head, "_DEFAULT_CONFIG", Path("/no/such/decode_head.active.json")):
            os.environ["VALHALLA_COMPLETION_PORT"] = "18082"
            os.environ["VALHALLA_COMPLETION_MODEL"] = "mistral-24b-valhalla-q4"
            os.environ["VALHALLA_MISTRAL_URL"] = "http://127.0.0.1:19999/v1/chat/completions"
            cfg = decode_head.settings()
        self.assertEqual(cfg["url"], "http://127.0.0.1:18082/v1/chat/completions")
        self.assertEqual(cfg["model"], "mistral-24b-valhalla-q4")
        self.assertEqual(cfg["source"]["url"], "VALHALLA_COMPLETION_PORT")

    def test_config_file_used_when_env_unset(self):
        with _EnvGuard(), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attach.json"
            path.write_text(json.dumps({
                "url": "http://127.0.0.1:18082/v1/chat/completions",
                "model": "mistral-24b-valhalla-q4",
            }), encoding="utf-8")
            os.environ["VALHALLA_DECODE_HEAD_CONFIG"] = str(path)
            cfg = decode_head.settings()
        self.assertEqual(cfg["port"], 18082)
        self.assertEqual(cfg["model"], "mistral-24b-valhalla-q4")
        self.assertEqual(cfg["source"]["url"], "config_file")

    def test_env_overrides_config_file(self):
        with _EnvGuard(), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attach.json"
            path.write_text(json.dumps({
                "url": "http://127.0.0.1:19999/v1/chat/completions",
                "model": "other",
            }), encoding="utf-8")
            os.environ["VALHALLA_DECODE_HEAD_CONFIG"] = str(path)
            os.environ["VALHALLA_DECODE_HEAD_URL"] = "http://127.0.0.1:18082/v1/chat/completions"
            os.environ["VALHALLA_DECODE_HEAD_MODEL"] = "mistral-24b-valhalla-q4"
            cfg = decode_head.settings()
        self.assertEqual(cfg["port"], 18082)
        self.assertEqual(cfg["model"], "mistral-24b-valhalla-q4")

    def test_disable_flags(self):
        with _EnvGuard():
            for flag in ("off", "0", "false", "disabled", "none", "native", "no"):
                os.environ["VALHALLA_DECODE_HEAD"] = flag
                self.assertFalse(decode_head.enabled(), flag)
            os.environ["VALHALLA_DECODE_HEAD"] = "mistral"
            self.assertTrue(decode_head.enabled())
            os.environ["VALHALLA_DECODE_HEAD"] = "llama"
            self.assertTrue(decode_head.enabled())

    def test_chat_completions_fills_model_and_raises_window_hint(self):
        with _EnvGuard():
            os.environ["VALHALLA_DECODE_HEAD_URL"] = "http://127.0.0.1:18082/v1/chat/completions"
            os.environ["VALHALLA_DECODE_HEAD_MODEL"] = "mistral-24b-valhalla-q4"
            captured = {}

            def fake_open(request, timeout=0):
                captured["url"] = request.full_url
                captured["payload"] = json.loads(request.data.decode())
                raise HTTPError(
                    request.full_url, 400,
                    "Bad Request",
                    hdrs=None,
                    fp=BytesIO(b'{"error":{"message":"n_ctx exceeded"}}'),
                )

            with patch("valhalla_server.decode_head.urlopen", fake_open):
                with self.assertRaises(RuntimeError) as ctx:
                    decode_head.chat_completions({"messages": [], "max_tokens": 8})
        self.assertEqual(captured["url"], "http://127.0.0.1:18082/v1/chat/completions")
        self.assertEqual(captured["payload"]["model"], "mistral-24b-valhalla-q4")
        self.assertIn("Local judge returned HTTP 400", str(ctx.exception))
        self.assertIn("context-window", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
