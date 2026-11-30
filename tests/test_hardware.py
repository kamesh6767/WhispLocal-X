"""Tests for hardware detection, GPU-first backend selection, and CPU fallback.

Includes mocked tests (safe for CPU-only CI) and an optional real-hardware
integration test when CUDA + cached base model are present locally.
"""
import os
import sys
import types
from unittest import mock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "whisp"))

import hardware  # noqa: E402
import transcriber as tr  # noqa: E402
from hardware import HardwareProfile, recommended_cpu_threads, select_backend  # noqa: E402


def _rtx4060_profile(**overrides):
    base = HardwareProfile(
        os_name="Windows-11",
        cpu_name="AMD Ryzen 7 7435HS",
        physical_cores=8,
        logical_cores=16,
        ram_total_mb=16200,
        ram_available_mb=6000,
        nvidia_gpu_detected=True,
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        vram_total_mb=8188,
        vram_used_mb=1400,
        vram_free_mb=6500,
        driver_version="596.36",
        compute_capability="8.9",
        cuda_device_count=1,
        cuda_compute_types=("bfloat16", "float16", "float32", "int8", "int8_float16"),
        cpu_compute_types=("float32", "int8", "int8_float32"),
        cuda_runtime_ready=True,
        cuda_dll_dir=r"C:\cuda\bin",
        cuda_status_reason="cuBLAS 12 loaded",
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


def test_select_backend_prefers_cuda_fp16_on_rtx4060():
    dev, ctype, _ = select_backend(_rtx4060_profile(), "auto", "auto", "base")
    assert (dev, ctype) == ("cuda", "float16")


def test_select_backend_drops_to_int8_float16_when_vram_tight():
    # Enough for int8_float16 (~1150 MiB), below FP16 requirement (1900+256 MiB).
    prof = _rtx4060_profile(vram_free_mb=1400)
    dev, ctype, _ = select_backend(prof, "auto", "auto", "medium")
    assert (dev, ctype) == ("cuda", "int8_float16")


def test_select_backend_falls_back_to_cpu_when_cuda_dlls_missing():
    prof = _rtx4060_profile(
        cuda_runtime_ready=False,
        cuda_status_reason="cublas64_12.dll not found",
    )
    dev, ctype, reason = select_backend(prof, "auto", "auto", "base")
    assert (dev, ctype) == ("cpu", "int8")
    assert "cublas64_12.dll" in reason


def test_select_backend_respects_explicit_cpu_override():
    dev, ctype, _ = select_backend(_rtx4060_profile(), "cpu", "auto", "base")
    assert (dev, ctype) == ("cpu", "int8")


def test_recommended_cpu_threads_avoids_smt_oversubscription():
    prof = _rtx4060_profile(physical_cores=8, logical_cores=16)
    assert recommended_cpu_threads(prof, 0) == 8
    assert recommended_cpu_threads(prof, 4) == 4


def test_probe_hardware_never_assumes_cuda_when_cublas_missing():
    fake_ct2 = types.SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda dev: (
            {"float16", "int8"} if dev == "cuda" else {"int8", "float32"}
        ),
    )
    with mock.patch.dict(sys.modules, {"ctranslate2": fake_ct2}), \
            mock.patch.object(hardware, "get_gpu_info",
                              return_value=(True, "RTX 4060", 8188, 1000, 7188, "596.36", "8.9")), \
            mock.patch.object(hardware, "prepare_cuda_runtime",
                              return_value=(False, None, "cublas64_12.dll not found")):
        prof = hardware.probe_hardware()
    assert prof.nvidia_gpu_detected is True
    assert prof.cuda_device_count == 1
    assert prof.cuda_runtime_ready is False


def test_transcriber_cuda_verification_failure_falls_back_to_cpu(monkeypatch):
    prof = _rtx4060_profile()
    constructed = []

    class FakeModel:
        def __init__(self, name, **kw):
            constructed.append((name, kw))
            self.device = kw["device"]
            self.model = types.SimpleNamespace(encode=lambda *a: None)

        def transcribe(self, *a, **kw):
            if self.device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            info = types.SimpleNamespace(language="en", language_probability=0.95)
            return [types.SimpleNamespace(text="hello")], info

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    np = pytest.importorskip("numpy")

    t = tr.Transcriber({"model": "base", "inference_backend": "auto"}, hardware_profile=prof)
    t.load()
    assert t.active_device == "cpu"
    assert t.active_compute_type == "int8"
    assert "cublas64_12.dll" in (t.fallback_reason or "")
    # Initial CUDA fp16, auto CUDA int8_float16, then CPU int8 fallback
    assert constructed[-1][1]["device"] == "cpu"
    txt, lang, _ = t.transcribe(np.zeros(1600, dtype=np.float32))
    assert txt == "hello" and lang == "en"


def test_transcriber_runtime_cuda_error_retries_on_cpu(monkeypatch):
    prof = _rtx4060_profile()
    calls = []

    class FakeModel:
        def __init__(self, name, **kw):
            self.device = kw["device"]
            self.model = types.SimpleNamespace(encode=lambda *a: None)
            self._count = 0

        def transcribe(self, *a, **kw):
            calls.append(self.device)
            self._count += 1
            if self.device == "cuda" and self._count > 1:
                raise RuntimeError("CUDA out of memory")
            info = types.SimpleNamespace(language="en", language_probability=0.99)
            return [types.SimpleNamespace(text="recovered on cpu")], info

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    np = pytest.importorskip("numpy")

    t = tr.Transcriber({"model": "base", "inference_backend": "auto"}, hardware_profile=prof)
    t.load()
    assert t.active_device == "cuda"
    txt, _, _ = t.transcribe(np.ones(16000, dtype=np.float32))
    assert txt == "recovered on cpu"
    assert t.active_device == "cpu"
    assert t.active_compute_type == "int8"


def test_real_cuda_and_cpu_transcription_smoke():
    """Real hardware validation: runs only when local CUDA + cached base model exist."""
    np = pytest.importorskip("numpy")
    prof = hardware.probe_hardware()
    if not prof.cuda_runtime_ready:
        pytest.skip(f"CUDA not ready on host: {prof.cuda_status_reason}")

    # Verify real CUDA FP16 model loads and executes inference.
    t_gpu = tr.Transcriber(
        {"model": "base", "inference_backend": "cuda", "compute_type": "float16"},
        hardware_profile=prof,
    )
    try:
        t_gpu.load()
    except tr.ModelLoadError as e:
        pytest.skip(f"Base model not cached locally: {e}")
    assert t_gpu.active_device == "cuda"
    assert t_gpu.active_compute_type == "float16"
    t_gpu.transcribe(np.zeros(16000, dtype=np.float32))
    t_gpu.unload()

    # Verify real CPU INT8 fallback works identically.
    t_cpu = tr.Transcriber(
        {"model": "base", "inference_backend": "cpu", "compute_type": "int8"},
        hardware_profile=prof,
    )
    t_cpu.load()
    assert t_cpu.active_device == "cpu"
    assert t_cpu.active_compute_type == "int8"
    t_cpu.transcribe(np.zeros(16000, dtype=np.float32))
    t_cpu.unload()
