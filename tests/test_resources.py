"""Phase 6 tests: VRAM/RAM budgeting, duplicate-model prevention, sequential
GPU scheduling with strict speech priority, idle unloading, and real-hardware
load/transcribe/unload memory stability.
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "whisp"))

import hardware  # noqa: E402
import locallm  # noqa: E402
import resources  # noqa: E402
import transcriber  # noqa: E402


def _make_profile(
    *,
    vram_total=8188,
    vram_free=6500,
    ram_total=16192,
    ram_avail=6000,
    cuda_ready=True,
):
    return hardware.HardwareProfile(
        os_name="Windows 11",
        cpu_name="AMD Ryzen 7",
        physical_cores=8,
        logical_cores=16,
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        nvidia_gpu_detected=cuda_ready,
        gpu_name="RTX 4060" if cuda_ready else None,
        vram_total_mb=vram_total if cuda_ready else 0,
        vram_used_mb=(vram_total - vram_free) if cuda_ready else 0,
        vram_free_mb=vram_free if cuda_ready else 0,
        driver_version="596.36" if cuda_ready else None,
        compute_capability="8.9" if cuda_ready else None,
        cuda_device_count=1 if cuda_ready else 0,
        cuda_compute_types=("float16", "int8", "int8_float16") if cuda_ready else (),
        cpu_compute_types=("int8", "float32"),
        cuda_runtime_ready=cuda_ready,
        cuda_dll_dir=None,
        cuda_status_reason="ok",
    )


class ResourceBudgetTests(unittest.TestCase):
    def test_vram_limit_steps_compute_down_and_falls_back_to_cpu(self):
        prof = _make_profile(vram_free=6500)
        # Unlimited -> CUDA float16 for base
        dev0, ct0, _ = hardware.select_backend(prof, model_name="base", max_vram_mb=0)
        self.assertEqual((dev0, ct0), ("cuda", "float16"))

        # Tight cap 450 MiB -> base float16 (320+256) too high, fits int8_float16 (200+192)
        dev1, ct1, _ = hardware.select_backend(prof, model_name="base", max_vram_mb=450)
        self.assertEqual((dev1, ct1), ("cuda", "int8_float16"))

        # Very tight cap 250 MiB -> falls back to CPU int8
        dev2, ct2, _ = hardware.select_backend(prof, model_name="base", max_vram_mb=250)
        self.assertEqual((dev2, ct2), ("cpu", "int8"))

    def test_recommend_model_adapts_to_hardware_tiers(self):
        rtx = _make_profile(vram_free=6500)
        model_hi, _ = resources.recommend_model_for_hardware(rtx)
        self.assertEqual(model_hi, "large-v3-turbo")

        mid = _make_profile(vram_free=1400)
        model_mid, _ = resources.recommend_model_for_hardware(mid)
        self.assertEqual(model_mid, "small")

        cpu_low = _make_profile(cuda_ready=False, ram_avail=1800)
        model_cpu, _ = resources.recommend_model_for_hardware(cpu_low)
        self.assertEqual(model_cpu, "tiny")


class DuplicateAndPriorityTests(unittest.TestCase):
    def test_registering_replacement_model_unloads_previous_instance(self):
        rm = resources.ResourceManager({})
        t1 = mock.MagicMock()
        t2 = mock.MagicMock()
        rm.register_stt(t1)
        rm.register_stt(t2)
        t1.unload.assert_called_once()

        l1 = mock.MagicMock()
        l2 = mock.MagicMock()
        rm.register_llm(l1)
        rm.register_llm(l2)
        l1.unload.assert_called_once()

    def test_speech_preempts_resident_gpu_llm_and_blocks_concurrent_llm(self):
        rm = resources.ResourceManager({"llm_concurrent_gpu": False})
        llm = locallm.LocalLLM("models/qwen.gguf", resources=rm)
        fake_sess = mock.MagicMock()
        llm._session = fake_sess

        entered_speech = threading.Event()
        release_speech = threading.Event()
        llm_result = {}

        def _speech_worker():
            with rm.speech_turn(need_vram_mb=320):
                entered_speech.set()
                release_speech.wait(timeout=2.0)

        t_stt = threading.Thread(target=_speech_worker, daemon=True)
        t_stt.start()
        self.assertTrue(entered_speech.wait(timeout=2.0))

        # LLM must have been unloaded/preempted before STT proceeded.
        self.assertIsNone(llm._session)
        self.assertEqual(rm.preemptions, 1)

        # While speech holds GPU, LLM must NOT acquire GPU concurrently.
        with rm.llm_turn(timeout=0.05, gpu_needed=True) as granted:
            llm_result["granted"] = granted
        self.assertFalse(llm_result["granted"])

        release_speech.set()
        t_stt.join(timeout=2.0)

        # After speech releases, LLM turn succeeds again.
        with rm.llm_turn(timeout=0.5, gpu_needed=True) as granted_after:
            self.assertTrue(granted_after)

    def test_concurrent_gpu_can_be_opted_in(self):
        rm = resources.ResourceManager({"llm_concurrent_gpu": True})
        entered = threading.Event()
        release = threading.Event()

        def _stt():
            with rm.speech_turn():
                entered.set()
                release.wait(timeout=2.0)

        t = threading.Thread(target=_stt, daemon=True)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))
        with rm.llm_turn(timeout=0.2, gpu_needed=True) as granted:
            self.assertTrue(granted)
        release.set()
        t.join(timeout=2.0)

    def test_idle_timeout_unloads_resident_models(self):
        rm = resources.ResourceManager({"model_idle_unload_seconds": 1})
        stt = mock.MagicMock()
        stt.loaded = True
        llm = mock.MagicMock()
        llm.healthy.return_value = True
        rm.register_stt(stt)
        rm.register_llm(llm)

        with rm.speech_turn():
            pass

        # Wait past 1s idle timeout
        time.sleep(1.3)
        stt.unload.assert_called()
        llm.unload.assert_called()

    def test_snapshot_reports_memory_and_residency(self):
        rm = resources.ResourceManager({"max_vram_mb": 4096, "max_ram_mb": 8192})
        snap = rm.snapshot()
        self.assertIn("process_rss_mb", snap)
        self.assertIn("ram_available_mb", snap)
        self.assertIn("vram_free_mb", snap)
        self.assertEqual(snap["max_vram_mb"], 4096)
        self.assertEqual(snap["max_ram_mb"], 8192)
        self.assertFalse(snap["allow_concurrent_gpu"])

    def test_transcriber_shares_single_loaded_model_and_records_stt_run(self):
        rm = resources.ResourceManager({})
        fake_model = mock.MagicMock()
        fake_info = type("I", (), {"language": "en", "language_probability": 0.99})
        fake_model.transcribe.return_value = ([type("S", (), {"text": "hello"})()], fake_info)

        t = transcriber.Transcriber(
            {"model": "base", "inference_backend": "cpu"},
            hardware_profile=_make_profile(cuda_ready=False),
            resources=rm,
        )
        t._model = fake_model
        txt1, _, _ = t.transcribe([0.1] * 8000, pre_trimmed=True)
        txt2, _, _ = t.transcribe([0.1] * 8000, pre_trimmed=True)
        self.assertEqual((txt1, txt2), ("hello", "hello"))
        self.assertEqual(rm.stt_runs, 2)


class RealMemoryStabilityTests(unittest.TestCase):
    def test_real_cuda_load_transcribe_unload_stability(self):
        prof = hardware.probe_hardware()
        if not prof.cuda_runtime_ready:
            self.skipTest(f"CUDA unavailable: {prof.cuda_status_reason}")

        rm = resources.ResourceManager({})
        t = transcriber.Transcriber(
            {"model": "base", "inference_backend": "cuda", "compute_type": "float16"},
            hardware_profile=prof,
            resources=rm,
        )
        audio = np.zeros(16000, dtype=np.float32)

        # Warm up first CUDA driver/cuBLAS context cycle so subsequent cycles
        # isolate per-cycle leakage rather than one-time context initialization.
        t.load()
        t.transcribe(audio, pre_trimmed=True)
        vram_loaded_1 = hardware.get_gpu_info()[3]
        t.unload()
        rss_after_1, _ = resources.get_process_memory_mb()
        vram_after_1 = hardware.get_gpu_info()[3]

        for _ in range(2):
            t.load()
            t.transcribe(audio, pre_trimmed=True)
            t.unload()

        rss_after_3, _ = resources.get_process_memory_mb()
        vram_after_3 = hardware.get_gpu_info()[3]

        self.assertFalse(t.loaded)
        self.assertGreater(vram_loaded_1, 0)
        # Unloading released model weights back below loaded level on Cycle 1.
        self.assertLessEqual(vram_after_1, vram_loaded_1)
        # Repeated load/transcribe/unload cycles must not accumulate RSS/VRAM linearly.
        self.assertLess(vram_after_3 - vram_after_1, 250)
        if rss_after_1 > 0:
            self.assertLess(rss_after_3 - rss_after_1, 150)


if __name__ == "__main__":
    unittest.main()
