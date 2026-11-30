"""Phase 8 tests: Windows application startup, singleton instance locking,
background thread initialization, and clean orderly shutdown + launcher
self-test verification.
"""
from __future__ import annotations

import importlib.util
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_HAVE_FULL_RUNTIME = all(
    importlib.util.find_spec(mod) is not None
    for mod in (
        "faster_whisper", "ctranslate2", "onnxruntime",
        "tokenizers", "pystray", "PIL", "keyboard", "pyperclip", "websockets",
    )
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "whisp"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "packaging"))

import numpy  # noqa: E402, F401

_STUBS = {name: mock.MagicMock() for name in (
    "keyboard", "pyperclip", "pystray", "PIL", "PIL.Image", "PIL.ImageDraw",
    "sounddevice", "websockets",
)}
with mock.patch.dict(sys.modules, _STUBS):
    import app as app_mod  # noqa: E402
    import configcheck  # noqa: E402

import launcher  # noqa: E402


class SingletonGuardTests(unittest.TestCase):
    def test_acquire_single_instance_binds_and_detects_second_instance(self):
        # Probe an ephemeral port to avoid interfering with any live tray instance.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()

        with mock.patch.object(app_mod, "SINGLE_INSTANCE_PORT", port):
            first = app_mod.acquire_single_instance()
            self.assertIsNotNone(first)
            try:
                second = app_mod.acquire_single_instance()
                self.assertIsNone(second)
            finally:
                first.close()

            # Once closed, port can be acquired again on relaunch.
            rebound = app_mod.acquire_single_instance()
            self.assertIsNotNone(rebound)
            rebound.close()


class StartupAndShutdownTests(unittest.TestCase):
    def test_app_startup_and_clean_shutdown_tears_down_threads_and_models(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = configcheck.FALLBACKS.copy()
            cfg["bridge_enabled"] = False
            cfg["auto_select_mic"] = False
            cfg["sound_cues"] = False

            fake_tray = mock.MagicMock()
            fake_overlay = mock.MagicMock()
            fake_kb = mock.MagicMock()
            fake_recorder = mock.MagicMock()
            fake_transcriber = mock.MagicMock()
            fake_transcriber.model_name = "base"
            fake_transcriber.active_device = "cuda"
            fake_transcriber.active_compute_type = "float16"
            fake_transcriber.fallback_reason = None
            fake_llm = mock.MagicMock()
            fake_bridge = mock.MagicMock()

            fake_timer = mock.MagicMock()

            def stop_on_overlay_run():
                # Simulate model finishing preload then user quitting from tray.
                a._model_ready.wait(timeout=2.0)
                a.quit()

            fake_overlay.run.side_effect = stop_on_overlay_run

            with mock.patch.object(app_mod, "APP_DIR", tmpdir), \
                 mock.patch.object(app_mod, "HISTORY_PATH", str(Path(tmpdir) / "history.jsonl")), \
                 mock.patch.object(app_mod, "LOG_PATH", str(Path(tmpdir) / "whisp.log")), \
                 mock.patch.object(app_mod, "rotate_log"), \
                 mock.patch.object(app_mod.configio, "load_config", return_value=cfg), \
                 mock.patch.object(app_mod, "Recorder", return_value=fake_recorder), \
                 mock.patch.object(app_mod, "Transcriber", return_value=fake_transcriber), \
                 mock.patch.object(app_mod, "LocalLLM") as mock_llm_cls, \
                 mock.patch.object(app_mod, "Overlay", return_value=fake_overlay), \
                 mock.patch.object(app_mod, "Bridge", return_value=fake_bridge), \
                 mock.patch.object(app_mod, "build_tray", return_value=fake_tray), \
                 mock.patch.object(app_mod, "keyboard", fake_kb), \
                 mock.patch.object(app_mod.CommandEngine, "_build_index"), \
                 mock.patch.object(app_mod.threading, "Timer", return_value=fake_timer), \
                 mock.patch.object(app_mod.logging, "shutdown"):
                mock_llm_cls.from_config.return_value = fake_llm
                a = app_mod.App()
                a.run()

                # Controller thread must unwind promptly after quit().
                self.assertIsNotNone(a._ctrl_thread)
                a._ctrl_thread.join(timeout=2.0)
                self.assertFalse(a._ctrl_thread.is_alive())

                fake_transcriber.load.assert_called_once()
                fake_transcriber.unload.assert_called()
                fake_llm.unload.assert_called()
                fake_recorder.abort.assert_called_once()
                fake_bridge.stop.assert_called_once()
                fake_overlay.post.assert_any_call("quit")
                fake_tray.stop.assert_called_once()
                fake_timer.start.assert_called_once()
                fake_timer.cancel.assert_called_once()


class PackagingSelfTestChecks(unittest.TestCase):
    @unittest.skipUnless(_HAVE_FULL_RUNTIME, "full runtime dependencies not installed")
    def test_launcher_self_test_imports_all_required_modules_and_vad_asset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(launcher, "APP_DIR", tmpdir):
                rc = launcher.self_test()
                report_path = Path(tmpdir) / "self-test.txt"
                msg = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
                self.assertEqual(rc, 0, msg=msg)
                report = report_path.read_text(encoding="utf-8")
                self.assertIn("self-test PASSED", report)
                self.assertIn("import hardware", report)
                self.assertIn("import resources", report)
                self.assertIn("import vad", report)
                self.assertIn("silero_vad", report)


if __name__ == "__main__":
    unittest.main()
