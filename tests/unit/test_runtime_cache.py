import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.unit import _helpers  # noqa: F401
from valhalla_server import config, runtime


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


class CachePurgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self.tmp.name) / ".cache"
        self.cache.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_purge_removes_dead_owner_plaintext_and_keeps_live(self):
        dead = _dead_pid()
        live = os.getpid()
        stale = self.cache / f"valhalla_base_{dead}_abc123.exe"
        stale.write_bytes(b"MZ" + b"\0" * 100)
        mine = self.cache / f"valhalla_base_{live}_zzz.exe"
        mine.write_bytes(b"MZ")
        odd = self.cache / "something.exe"
        odd.write_bytes(b"MZ")
        legacy_dir = self.cache / "unified-core-v1"  # no .owner: pre-hygiene leftover
        legacy_dir.mkdir()
        (legacy_dir / "model.safetensors").write_bytes(b"\0" * 1000)
        dead_dir = self.cache / "dead-model"
        dead_dir.mkdir()
        (dead_dir / runtime.OWNER_FILE).write_text(str(dead))
        (dead_dir / "model.safetensors").write_bytes(b"\0" * 10)
        live_dir = self.cache / "live-model"
        live_dir.mkdir()
        (live_dir / runtime.OWNER_FILE).write_text(str(live))
        (live_dir / "model.safetensors").write_bytes(b"\0" * 10)

        report = runtime.purge_stale_cache(self.cache)

        self.assertFalse(stale.exists())
        self.assertFalse(odd.exists())
        self.assertFalse(legacy_dir.exists())
        self.assertFalse(dead_dir.exists())
        self.assertTrue(mine.exists())
        self.assertTrue(live_dir.exists())
        self.assertEqual(report["files"], 2)
        self.assertEqual(report["dirs"], 2)
        self.assertEqual(report["kept"], 2)
        self.assertEqual(report["failed"], [])
        self.assertGreaterEqual(report["bytes"], 1000)

    def test_purge_missing_dir_is_noop(self):
        report = runtime.purge_stale_cache(self.cache / "nope")
        self.assertEqual(report["files"], 0)
        self.assertFalse(report.get("skipped"))

    def test_purge_skips_default_and_old_isolated_product_caches(self):
        default = Path(config.ROOT) / "runtime" / ".cache"
        old = Path(config.ROOT) / "output" / "eval-boost-p0p1-20261126" / "isolated-cache"
        t46 = Path(config.ROOT) / "output" / "local-official-fate-20261126" / "isolated-cache"
        for path in (default, old, t46):
            self.assertTrue(runtime.cache_purge_blocked(path), path)
            before = list(path.rglob("*")) if path.exists() else []
            report = runtime.purge_stale_cache(path)
            after = list(path.rglob("*")) if path.exists() else []
            self.assertTrue(report["skipped"], path)
            self.assertEqual(report["reason"], "protected_product_cache")
            self.assertEqual(report["files"], 0)
            self.assertEqual(report["dirs"], 0)
            self.assertEqual(before, after)

    def test_live_random_suffix_with_underscore_is_preserved(self):
        mine = self.cache / f"valhalla_base_{os.getpid()}_ab_cd.exe"
        mine.write_bytes(b"MZ")
        report = runtime.purge_stale_cache(self.cache)
        self.assertTrue(mine.exists())
        self.assertEqual(report['kept'], 1)

    def test_pid_alive(self):
        self.assertTrue(runtime.pid_alive(os.getpid()))
        self.assertFalse(runtime.pid_alive(_dead_pid()))
        self.assertFalse(runtime.pid_alive(0))

    def test_engine_decrypts_to_unique_pid_file_and_cleanup_removes_it(self):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: F401
        from valhalla_server.valenc import encrypt_file

        key = os.urandom(32)
        enc_dir = Path(self.tmp.name) / "runtime"
        enc_dir.mkdir()
        plain = Path(self.tmp.name) / "plain.exe"
        plain.write_bytes(b"MZ" + os.urandom(64))
        encrypt_file(plain, enc_dir / "valhalla_base.exe.enc", key)
        hook = mock.Mock()
        with mock.patch.object(config, "CACHE", self.cache), \
                mock.patch.object(runtime, "RUNTIME_ENC", enc_dir), \
                mock.patch.object(runtime, "VALHALLA_HOME", Path(self.tmp.name) / "no-home"), \
                mock.patch.object(runtime, "load_key", return_value=key), \
                mock.patch.object(runtime, "_live", {}), \
                mock.patch.object(runtime, "_owned_dirs", set()), \
                mock.patch.object(runtime, "_hooks", []):
            exe = runtime.engine("valhalla_base.exe")
            self.assertEqual(exe.parent, self.cache)
            self.assertTrue(exe.name.startswith(f"valhalla_base_{os.getpid()}_"))
            self.assertEqual(exe.read_bytes(), plain.read_bytes())
            self.assertEqual(runtime.engine("valhalla_base.exe"), exe)  # reused, not re-decrypted
            model_dir = self.cache / "m1"
            runtime.own_dir(model_dir)
            (model_dir / "model.safetensors").write_bytes(b"w")
            runtime.on_shutdown(hook)
            # A live owner survives purge (e.g. a second server start).
            runtime.purge_stale_cache(self.cache)
            self.assertTrue(exe.exists() and model_dir.exists())
            runtime.cleanup()
            hook.assert_called_once()
            self.assertFalse(exe.exists())
            self.assertFalse(model_dir.exists())
            self.assertEqual(list(self.cache.iterdir()), [])

    def test_bad_decrypt_leaves_no_plaintext(self):
        from valhalla_server.valenc import encrypt_file

        key = os.urandom(32)
        enc_dir = Path(self.tmp.name) / "runtime"
        enc_dir.mkdir()
        plain = Path(self.tmp.name) / "plain.bin"
        plain.write_bytes(b"not an exe")
        encrypt_file(plain, enc_dir / "valhalla_base.exe.enc", key)
        with mock.patch.object(config, "CACHE", self.cache), \
                mock.patch.object(runtime, "RUNTIME_ENC", enc_dir), \
                mock.patch.object(runtime, "VALHALLA_HOME", Path(self.tmp.name) / "no-home"), \
                mock.patch.object(runtime, "load_key", return_value=key), \
                mock.patch.object(runtime, "_live", {}):
            with self.assertRaises(RuntimeError):
                runtime.engine("valhalla_base.exe")
        self.assertEqual(list(self.cache.iterdir()), [])


class DotenvTests(unittest.TestCase):
    def test_dotenv_does_not_override_real_env(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text('# c\nVLH_T_A="x y"\nexport VLH_T_B=2\nVLH_T_C=keep\nbad line\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {"VLH_T_C": "real"}, clear=False):
                applied = config.load_dotenv(p)
                self.assertEqual(os.environ["VLH_T_A"], "x y")
                self.assertEqual(os.environ["VLH_T_B"], "2")
                self.assertEqual(os.environ["VLH_T_C"], "real")
                self.assertNotIn("VLH_T_C", applied)
            for k in ("VLH_T_A", "VLH_T_B"):
                os.environ.pop(k, None)

    def test_runtime_code_has_no_hardcoded_machine_paths(self):
        pkg = Path(config.__file__).parent
        for name in ("config.py", "media.py", "valenc.py", "runtime.py", "inference.py",
                     "internal.py", "app.py", "sessions.py", "tenancy.py"):
            text = (pkg / name).read_text(encoding="utf-8-sig")
            self.assertNotIn("C:\\Ai", text, name)
            self.assertNotIn("C:/Ai", text, name)


if __name__ == "__main__":
    unittest.main()
