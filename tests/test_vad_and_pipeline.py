"""Phase 4 regression tests: Silero VAD gating, anti-aliased integer resample,
incremental snapshot cache, live device switching, and App pipeline wiring.
"""
from __future__ import annotations

import builtins
import importlib.util
import sys
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "whisp"))

import audio as audio_mod  # noqa: E402
import configcheck  # noqa: E402
import vad  # noqa: E402

_HAVE_FASTER_WHISPER = importlib.util.find_spec("faster_whisper") is not None
_STUBS = {name: mock.MagicMock() for name in (
    "keyboard", "pyperclip", "pystray", "PIL", "PIL.Image", "PIL.ImageDraw",
    "sounddevice", "websockets",
)}
with mock.patch.dict(sys.modules, _STUBS):
    import app as app_mod  # noqa: E402


class VadDetectionTests(unittest.TestCase):
    def test_empty_and_none_return_empty_result(self):
        for sample in (None, np.array([], dtype=np.float32)):
            res = vad.detect_speech(sample)
            self.assertFalse(res.has_speech)
            self.assertEqual(res.reason, "empty")
            self.assertEqual(len(res.audio), 0)

    def test_constant_dc_bias_rejected_before_vad(self):
        dc = np.full(16000, 0.05, dtype=np.float32)
        res = vad.detect_speech(dc)
        self.assertFalse(res.has_speech)
        self.assertEqual(res.reason, "silent_or_dc")
        self.assertGreater(res.rms_level, 0.04)
        self.assertLess(res.ac_rms_level, 1e-4)

    def test_vad_disabled_skips_silero_and_removes_dc_bias(self):
        t = np.linspace(0.0, 1.0, 16000, endpoint=False, dtype=np.float32)
        tone_plus_dc = (0.1 * np.sin(2.0 * np.pi * 440.0 * t) + 0.02).astype(np.float32)
        res = vad.detect_speech(tone_plus_dc, enabled=False)
        self.assertTrue(res.has_speech)
        self.assertFalse(res.vad_used)
        self.assertFalse(res.vad_trimmed)
        self.assertEqual(res.reason, "vad_disabled")
        self.assertLess(abs(float(np.mean(res.audio))), 1e-4)

    def test_missing_faster_whisper_falls_back_to_energy_gate(self):
        t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
        sig = (0.05 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
        orig_import = builtins.__import__

        def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "faster_whisper.vad" or name.startswith("faster_whisper"):
                raise ImportError("simulated missing faster_whisper")
            return orig_import(name, globals, locals, fromlist, level)

        with mock.patch("builtins.__import__", side_effect=blocked_import):
            res = vad.detect_speech(sig, enabled=True)

        self.assertTrue(res.has_speech)
        self.assertFalse(res.vad_used)
        self.assertFalse(res.vad_trimmed)
        self.assertEqual(res.reason, "energy_fallback")

    def test_chunks_trimmed_with_bridge_silence(self):
        x = np.arange(32000, dtype=np.float32) * 0.0 + 0.05
        # Modulate signal so AC RMS passes gate cleanly.
        x[::2] = -0.05
        chunks = [{"start": 1600, "end": 4800}, {"start": 16000, "end": 19200}]

        fake_fw = types.ModuleType("faster_whisper")
        fake_vad_mod = types.ModuleType("faster_whisper.vad")
        fake_vad_mod.VadOptions = lambda **kw: kw
        fake_vad_mod.get_speech_timestamps = lambda *_a, **_kw: chunks
        fake_fw.vad = fake_vad_mod

        with mock.patch.dict(
            sys.modules, {"faster_whisper": fake_fw, "faster_whisper.vad": fake_vad_mod}
        ):
            res = vad.detect_speech(x, sample_rate=16000, enabled=True)

        self.assertTrue(res.has_speech)
        self.assertTrue(res.vad_used)
        self.assertTrue(res.vad_trimmed)
        self.assertEqual(res.reason, "speech_detected")
        expected_bridge = int(16000 * vad._BRIDGE_SILENCE_MS / 1000)
        self.assertEqual(len(res.audio), 3200 + expected_bridge + 3200)
        self.assertAlmostEqual(res.speech_seconds, 6400 / 16000.0, places=4)

    @unittest.skipUnless(_HAVE_FASTER_WHISPER, "faster-whisper not installed")
    def test_real_silero_vad_rejects_60hz_hum_and_low_noise(self):
        rng = np.random.default_rng(12345)
        t = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
        hum = (0.015 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
        noise = (0.008 * rng.standard_normal(24000)).astype(np.float32)

        res_hum = vad.detect_speech(hum)
        res_noise = vad.detect_speech(noise)

        self.assertTrue(res_hum.vad_used)
        self.assertFalse(res_hum.has_speech)
        self.assertEqual(res_hum.reason, "no_speech_vad")
        self.assertTrue(res_noise.vad_used)
        self.assertFalse(res_noise.has_speech)
        self.assertEqual(res_noise.reason, "no_speech_vad")


class AudioPipelineTests(unittest.TestCase):
    def test_integer_decimation_48k_to_16k_exact_length_and_antialias(self):
        src_rate = 48000
        dst_rate = 16000
        t = np.linspace(0.0, 1.0, src_rate, endpoint=False, dtype=np.float32)
        wanted = 0.5 * np.sin(2.0 * np.pi * 500.0 * t)
        alias_tone = 0.5 * np.sin(2.0 * np.pi * 15000.0 * t)  # aliases near 1 kHz if unfiltered

        out_wanted = audio_mod.resample(wanted.astype(np.float32), src_rate, dst_rate)
        out_alias = audio_mod.resample(alias_tone.astype(np.float32), src_rate, dst_rate)

        self.assertEqual(len(out_wanted), 16000)
        self.assertEqual(len(out_alias), 16000)
        self.assertGreater(audio_mod.rms(out_wanted), 0.30)
        self.assertLess(audio_mod.rms(out_alias), 0.03)

    def test_recorder_switch_device_idle_vs_active(self):
        devices = [
            {
                "name": "Built-in Mic",
                "max_input_channels": 2,
                "hostapi": 0,
                "default_samplerate": 48000.0,
            },
            {
                "name": "USB Headset Mic",
                "max_input_channels": 1,
                "hostapi": 0,
                "default_samplerate": 16000.0,
            },
        ]
        hostapis = [{"name": "Windows WASAPI"}]
        with mock.patch.object(audio_mod.sd, "query_devices", return_value=devices), \
             mock.patch.object(audio_mod.sd, "query_hostapis", return_value=hostapis):
            rec = audio_mod.Recorder("Built-in Mic")
            self.assertEqual(rec._device_index, 0)

            self.assertTrue(rec.switch_device("USB Headset Mic"))
            self.assertEqual(rec.device, "USB Headset Mic")
            self.assertEqual(rec._device_index, 1)

            rec._stream = object()
            self.assertFalse(rec.switch_device("Built-in Mic"))
            self.assertEqual(rec.device, "USB Headset Mic")
            rec._stream = None

    def test_recorder_snapshot_incremental_cache_48k_and_16k(self):
        for rate in (16000, 48000):
            rec = audio_mod.Recorder()
            fake_stream = mock.MagicMock()
            rec._stream = fake_stream
            rec._sample_rate = rate

            block = int(rate * 0.1)
            t0 = np.full((block, 1), 0.25, dtype=np.float32)
            t1 = np.full((block, 1), -0.50, dtype=np.float32)
            rec._on_audio(t0, block, None, None)

            snap1 = rec.snapshot()
            self.assertIsNotNone(snap1)
            self.assertEqual(len(snap1), 1600)

            rec._on_audio(t1, block, None, None)
            snap2 = rec.snapshot()
            self.assertIsNotNone(snap2)
            self.assertEqual(len(snap2), 3200)
            self.assertAlmostEqual(float(np.mean(snap2[:1400])), 0.25, places=3)
            self.assertAlmostEqual(float(np.mean(snap2[1800:])), -0.50, places=3)

            out = rec.stop()
            self.assertEqual(len(out), 3200)
            self.assertEqual(rec._snap_count, 0)
            self.assertEqual(rec._snap_chunks, [])


class FakeOverlay:
    def __init__(self):
        self.events = []

    def post(self, ev):
        self.events.append(ev)


class AppVadIntegrationTests(unittest.TestCase):
    def _bare_app(self, audio_data):
        a = app_mod.App.__new__(app_mod.App)
        a.config = configcheck.FALLBACKS.copy()
        a.overlay = FakeOverlay()
        a._streamer = None
        a._take_timer = None
        a._take_id = 1
        a._process_lock = threading.Lock()
        a._config_lock = threading.Lock()
        a.task = "transcribe"
        a.incognito = False
        a.recorder = mock.MagicMock()
        a.recorder.stop.return_value = audio_data
        a.recorder.active_device_name = "Test Mic"
        a.recorder.device = "Test Mic"
        a.transcriber = mock.MagicMock()
        a.transcriber.transcribe.return_value = ("hello world", "en", 0.99)
        a.adaptive = mock.MagicMock()
        a.adaptive.preferred_language.return_value = None
        a.adaptive.learned_dictionary = {}
        a.llm = mock.MagicMock()
        a.llm.configured.return_value = False
        a.last_take = mock.MagicMock()
        a._cue = mock.MagicMock()
        a._context = mock.MagicMock(return_value=app_mod.appcontext.Context())
        a._deliver = mock.MagicMock()
        a._save_history = mock.MagicMock()
        return a

    def test_dc_offset_silence_is_rejected_without_transcribing(self):
        dc = np.full(16000, 0.04, dtype=np.float32)
        a = self._bare_app(dc)

        a._finish_recording_impl("transcribe", 1)

        a.transcriber.transcribe.assert_not_called()
        self.assertTrue(any(
            isinstance(ev, tuple) and ev[0] == "message" and "No voice detected" in ev[1]
            for ev in a.overlay.events
        ))

    def test_speech_passes_pre_trimmed_true_to_transcriber(self):
        sig = np.full(16000, 0.1, dtype=np.float32)
        sig[::2] = -0.1
        a = self._bare_app(sig)
        done = threading.Event()
        orig_process = a._process

        def tracked_process(*args, **kwargs):
            try:
                orig_process(*args, **kwargs)
            finally:
                done.set()

        a._process = tracked_process

        trimmed_audio = np.ones(4800, dtype=np.float32) * 0.1
        fake_vad = vad.VadResult(
            has_speech=True,
            audio=trimmed_audio,
            chunks=[{"start": 0, "end": 4800}],
            vad_used=True,
            vad_trimmed=True,
            rms_level=0.1,
            ac_rms_level=0.1,
            speech_seconds=0.3,
            reason="speech_detected",
        )
        with mock.patch.object(app_mod.vad, "detect_speech", return_value=fake_vad):
            a._finish_recording_impl("transcribe", 1)
            self.assertTrue(done.wait(timeout=3.0))

        a.transcriber.transcribe.assert_called_once()
        _, kwargs = a.transcriber.transcribe.call_args
        self.assertTrue(kwargs.get("pre_trimmed"))


if __name__ == "__main__":
    unittest.main()
