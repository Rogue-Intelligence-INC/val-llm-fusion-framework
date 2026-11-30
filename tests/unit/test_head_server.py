"""Environment-driven local llama-server launcher guards."""
import os
import unittest
from unittest import mock

from valhalla_server import head_server


def _reset() -> None:
    head_server._proc = None
    head_server._current = ""
    head_server._ngl = "99"
    head_server._sleep_idle_seconds = -1


def _value_after(args: list[str], flag: str) -> str | None:
    try:
        return args[args.index(flag) + 1]
    except (ValueError, IndexError):
        return None


class LauncherArgumentsTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset()

    def tearDown(self) -> None:
        _reset()

    def test_defaults_keep_full_gpu_and_no_sleep_flag(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            args = head_server._build_args(
                "model.gguf", "alias", 16384,
                head_server._ngl_setting(), head_server._sleep_idle_setting(),
            )
        self.assertEqual(_value_after(args, "-ngl"), "99")
        self.assertIsNone(_value_after(args, "--sleep-idle-seconds"))

    def test_env_configures_split_and_idle_unload(self):
        env = {
            "VALHALLA_LLAMA_NGL": "12",
            "VALHALLA_LLAMA_SLEEP_IDLE_SECONDS": "30",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            args = head_server._build_args(
                "model.gguf", "alias", 8192,
                head_server._ngl_setting(), head_server._sleep_idle_setting(),
            )
        self.assertEqual(_value_after(args, "-ngl"), "12")
        self.assertEqual(_value_after(args, "--sleep-idle-seconds"), "30")
        self.assertEqual(_value_after(args, "-c"), "8192")

    def test_sleep_zero_is_enabled_and_negative_one_disables(self):
        with mock.patch.dict(
            os.environ, {"VALHALLA_LLAMA_SLEEP_IDLE_SECONDS": "0"}, clear=True
        ):
            args = head_server._build_args(
                "model.gguf", "alias", 8192,
                head_server._ngl_setting(), head_server._sleep_idle_setting(),
            )
        self.assertEqual(_value_after(args, "--sleep-idle-seconds"), "0")

        with mock.patch.dict(
            os.environ, {"VALHALLA_LLAMA_SLEEP_IDLE_SECONDS": "-1"}, clear=True
        ):
            args = head_server._build_args(
                "model.gguf", "alias", 8192,
                head_server._ngl_setting(), head_server._sleep_idle_setting(),
            )
        self.assertIsNone(_value_after(args, "--sleep-idle-seconds"))

    def test_invalid_values_fall_back(self):
        for raw, expected in (("auto", "auto"), ("all", "all"),
                              ("oops", "99"), ("-4", "99")):
            with mock.patch.dict(os.environ, {"VALHALLA_LLAMA_NGL": raw}, clear=True):
                self.assertEqual(head_server._ngl_setting(), expected)
        for raw, expected in (("bad", -1), ("-5", -1), ("12", 12)):
            with mock.patch.dict(
                os.environ, {"VALHALLA_LLAMA_SLEEP_IDLE_SECONDS": raw}, clear=True
            ):
                self.assertEqual(head_server._sleep_idle_setting(), expected)


class StartTests(unittest.TestCase):
    def setUp(self) -> None:
        _reset()

    def tearDown(self) -> None:
        _reset()

    def test_start_uses_env_and_status_reports_it(self):
        env = {
            "VALHALLA_LLAMA_NGL": "12",
            "VALHALLA_LLAMA_SLEEP_IDLE_SECONDS": "5",
        }
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(head_server.subprocess, "Popen") as popen, \
             mock.patch.object(head_server, "_health", return_value=True):
            popen.return_value.poll.return_value = None
            self.assertTrue(head_server.start("model.gguf", alias="alias", ctx=8192))

        args = popen.call_args.args[0]
        self.assertEqual(_value_after(args, "-ngl"), "12")
        self.assertEqual(_value_after(args, "--sleep-idle-seconds"), "5")
        report = head_server.status()
        self.assertEqual(report["ngl"], "12")
        self.assertEqual(report["sleep_idle_seconds"], 5)
        self.assertEqual(report["gguf"], "model.gguf")


if __name__ == "__main__":
    unittest.main()
