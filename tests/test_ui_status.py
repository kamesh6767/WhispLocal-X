"""Phase 9 UI tests: WhispLocal X branding, status_snapshot telemetry, tray
status menu, overlay preview & badge states, latency stats, and Settings
persistence (preserving existing tkinter + pystray UI framework).
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "whisp"))

import numpy  # noqa: E402, F401

_STUBS = {name: mock.MagicMock() for name in (
    "keyboard", "pyperclip", "pystray", "PIL", "PIL.Image", "PIL.ImageDraw",
    "sounddevice", "websockets",
)}
with mock.patch.dict(sys.modules, _STUBS):
    import app as app_mod  # noqa: E402
    import appcontext  # noqa: E402
    import configcheck  # noqa: E402
    import history  # noqa: E402
    import locallm  # noqa: E402
    import overlay  # noqa: E402
    import settings  # noqa: E402
    import tray  # noqa: E402


class TelemetryAndStatsTests(unittest.TestCase):
    def _make_app(self):
        a = app_mod.App.__new__(app_mod.App)
        a.version = app_mod.__version__
        a.config = configcheck.FALLBACKS.copy()
        a.config["sound_cues"] = False
        a.hotkey = "right ctrl"
        a.state = app_mod.IDLE
        a.paused = False
        a.incognito = False
        a.task = "transcribe"
        a.last_preview = ""
        a._perf_samples = []
        a.lock = threading.Lock()
        a.transcriber = mock.MagicMock()
        a.transcriber.model_name = "base"
        a.transcriber.loaded = True
        a.transcriber.active_device = "cuda"
        a.transcriber.active_compute_type = "float16"
        a.transcriber.fallback_reason = None
        a.transcriber.last_error = None
        a.recorder = mock.MagicMock()
        a.recorder.active_device_name = "Realtek Array"
        a.recorder.device = "Realtek Array"
        a.recorder.using_fallback = False
        a.recorder.overflow_count = 0
        a.llm = locallm.LocalLLM("ollama:qwen3.5:4b")
        a.resources = mock.MagicMock()
        a.resources.snapshot.return_value = {
            "gpu_detected": True,
            "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "vram_used_mb": 2400,
            "vram_total_mb": 8188,
            "vram_free_mb": 5788,
            "ram_available_mb": 5000,
            "ram_total_mb": 16192,
            "process_rss_mb": 640,
        }
        return a

    def test_status_snapshot_reports_gpu_backend_vram_mic_and_perf(self):
        a = self._make_app()
        a._record_perf(4.0, 0.20, preview="Open Chrome and search YouTube")
        snap = a.status_snapshot()
        self.assertEqual(snap["product"], "WhispLocal X")
        self.assertEqual(snap["backend_label"], "CUDA FLOAT16")
        self.assertEqual(snap["gpu_name"], "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertEqual(snap["vram_total_mb"], 8188)
        self.assertEqual(snap["mic_name"], "Realtek Array")
        self.assertEqual(snap["last_preview"], "Open Chrome and search YouTube")
        self.assertAlmostEqual(snap["last_rtf"], 0.05, places=3)

    def test_status_snapshot_surfaces_fallback_and_errors(self):
        a = self._make_app()
        a.transcriber.active_device = "cpu"
        a.transcriber.active_compute_type = "int8"
        a.transcriber.fallback_reason = "CUDA float16 failed; fell back to CPU int8"
        snap = a.status_snapshot()
        self.assertEqual(snap["backend_label"], "CPU INT8 (fallback)")
        self.assertIn("fell back to CPU", snap["error_message"])

    def test_history_stats_computes_latency_and_rtf(self):
        entries = [
            {
                "ts": "2026-11-30 10:00:00",
                "text": "one two three",
                "task": "transcribe",
                "audio_s": 2.0,
                "processing_s": 0.2,
            },
            {
                "ts": "2026-11-30 10:01:00",
                "text": "four five six seven",
                "task": "transcribe",
                "audio_s": 4.0,
                "processing_s": 0.4,
            },
        ]
        st = history.stats(entries)
        self.assertEqual(st["last_processing_s"], 0.4)
        self.assertEqual(st["avg_processing_s"], 0.3)
        self.assertAlmostEqual(st["avg_rtf"], 0.1, places=3)

    def test_tray_status_formatting_and_branding(self):
        a = self._make_app()
        self.assertIn("CUDA FLOAT16", tray._status_summary(a, "backend"))
        self.assertIn("Realtek Array", tray._status_summary(a, "mic"))
        with mock.patch.dict(sys.modules, _STUBS):
            icon = tray.build_tray(a)
        self.assertIsNotNone(icon)

    def test_deliver_posts_preview_on_insert(self):
        a = self._make_app()
        a.ledger = mock.MagicMock()
        a.overlay = mock.MagicMock()
        a._wait_hotkey_release = lambda timeout=1.5: None
        a._cue = mock.MagicMock()
        ctx = appcontext.Context("notepad", "Notes", "Notepad", hwnd=1)
        with mock.patch.object(app_mod, "insert"), \
             mock.patch.object(app_mod.appcontext, "capture", return_value=ctx):
            a._deliver("Testing WhispLocal X preview.", ctx)
        a.overlay.post.assert_called_once_with(("preview", "Testing WhispLocal X preview."))


class TkinterUiWidgetTests(unittest.TestCase):
    def test_overlay_and_settings_and_stats_render_and_persist(self):
        import tkinter as tk
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as e:
            self.skipTest(f"Tkinter display unavailable: {e}")

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                hist_path = Path(tmpdir) / "history.jsonl"
                hist_entry = {
                    "ts": "2026-11-30 10:00:00",
                    "text": "hello world",
                    "task": "transcribe",
                    "audio_s": 2.0,
                    "processing_s": 0.15,
                }
                hist_path.write_text(json.dumps(hist_entry) + "\n", encoding="utf-8")
                saved_cfg = {}
                fake_app = TelemetryAndStatsTests()._make_app()
                fake_app.overlay = mock.MagicMock()
                fake_app.save_config = lambda c: saved_cfg.update(c)
                fake_app.reload_config = lambda: None

                with mock.patch.object(settings, "list_input_devices", return_value=["Test Mic"]), \
                     mock.patch.object(settings, "validate_hotkey", return_value=True):
                    sw = settings.SettingsWindow(root, fake_app)
                    self.assertIn("WhispLocal X", sw.win.title())
                    sw.inference_backend.set("cuda")
                    sw.compute_type.set("int8_float16")
                    sw.max_vram_mb.set("2048")
                    sw.ollama_model.set("qwen3.5:4b")
                    sw.save()

                self.assertEqual(saved_cfg["inference_backend"], "cuda")
                self.assertEqual(saved_cfg["compute_type"], "int8_float16")
                self.assertEqual(saved_cfg["max_vram_mb"], 2048)
                self.assertEqual(saved_cfg["ollama_model"], "qwen3.5:4b")

                st_win = settings.StatsWindow(root, str(hist_path), app=fake_app)
                self.assertIn("WhispLocal X", st_win.win.title())
                st_win.win.destroy()

                ov = overlay.Overlay()
                ov._apply(("preview", "Rendered preview"))
                ov._apply("recording")
                ov.root.destroy()
        finally:
            try:
                root.destroy()
            except Exception:
                pass


if __name__ == "__main__":
    unittest.main()
