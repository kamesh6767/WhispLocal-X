"""VRAM-aware and RAM-aware model lifecycle & sequential GPU scheduler.

Enforces three core guarantees for 8 GB VRAM / 16 GB RAM laptops:
1. Never run speech recognition (STT) and a local LLM concurrently on the
   GPU by default — STT strictly receives priority and preempts LLM GPU use.
2. Prevent duplicate STT or LLM model instances from occupying memory at once.
3. Monitor live GPU VRAM, system RAM, and process RSS, respecting configurable
   resource limits (``max_vram_mb``, ``max_ram_mb``, ``model_idle_unload_seconds``).
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import gc
import sys
import threading
import time
import weakref

import hardware
from logsetup import get_logger

_log = get_logger("resources")


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.GetCurrentProcess.argtypes = []
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
else:
    _k32 = None
    _psapi = None


def get_process_memory_mb() -> tuple[int, int]:
    """Return ``(rss_mb, private_mb)`` for the current process."""
    if sys.platform != "win32" or _k32 is None or _psapi is None:
        return 0, 0
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        hproc = _k32.GetCurrentProcess()
        if _psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            rss = int(pmc.WorkingSetSize // (1024 * 1024))
            priv = int(pmc.PagefileUsage // (1024 * 1024))
            return rss, priv
    except Exception:
        pass
    return 0, 0


def effective_vram_budget_mb(profile: hardware.HardwareProfile, max_vram_mb: int = 0) -> int:
    """Usable VRAM budget in MiB for the speech engine."""
    free_mb = int(getattr(profile, "vram_free_mb", 0) or 0)
    cap = int(max_vram_mb or 0)
    if cap > 0:
        return min(free_mb, cap) if free_mb > 0 else cap
    if free_mb > 0:
        return max(0, free_mb - 256)
    return 0


def effective_ram_budget_mb(profile: hardware.HardwareProfile, max_ram_mb: int = 0) -> int:
    """Usable system RAM budget in MiB."""
    avail_mb = int(getattr(profile, "ram_available_mb", 0) or 0)
    cap = int(max_ram_mb or 0)
    if cap > 0:
        return min(avail_mb, cap) if avail_mb > 0 else cap
    if avail_mb > 0:
        return max(256, avail_mb - 1024)
    return 0


def recommend_model_for_hardware(
    profile: hardware.HardwareProfile,
    max_vram_mb: int = 0,
    max_ram_mb: int = 0,
) -> tuple[str, str]:
    """Recommend the best speed/accuracy Whisper model for the host's limits."""
    if getattr(profile, "cuda_runtime_ready", False):
        budget = effective_vram_budget_mb(profile, max_vram_mb)
        if budget >= 3600:
            return "large-v3-turbo", f"{budget} MiB usable VRAM supports large-v3-turbo FP16"
        if budget >= 2200:
            return "medium", f"{budget} MiB usable VRAM supports medium FP16"
        if budget >= 900:
            return "small", f"{budget} MiB usable VRAM supports small FP16"
        if budget >= 350 or budget == 0:
            return "base", f"{budget} MiB usable VRAM supports base"
        return "tiny", f"tight VRAM budget ({budget} MiB); tiny recommended"

    ram_budget = effective_ram_budget_mb(profile, max_ram_mb)
    if ram_budget >= 2000:
        return "base", f"CPU mode with {ram_budget} MiB usable RAM; base int8 recommended"
    return "tiny", f"CPU mode with tight RAM ({ram_budget} MiB); tiny int8 recommended"


class ResourceManager:
    """Coordinates VRAM/RAM budgets, prevents duplicate models, and guarantees
    speech recognition receives priority over local LLM GPU work."""

    def __init__(self, config=None):
        self._cond = threading.Condition()
        self._stt_ref = None
        self._llm_ref = None
        self._stt_waiting = 0
        self._stt_active = 0
        self._llm_active = False
        self._gpu_owner = None  # None | "stt" | "llm"
        self.stt_runs = 0
        self.llm_runs = 0
        self.preemptions = 0
        self._last_activity = time.monotonic()
        self._idle_timer = None
        self.max_vram_mb = 0
        self.max_ram_mb = 0
        self.idle_unload_seconds = 0
        self.allow_concurrent_gpu = False
        if config:
            self.update_config(config)

    def update_config(self, config):
        with self._cond:
            self.max_vram_mb = max(0, int(config.get("max_vram_mb", 0) or 0))
            self.max_ram_mb = max(0, int(config.get("max_ram_mb", 0) or 0))
            self.idle_unload_seconds = max(
                0, int(config.get("model_idle_unload_seconds", 0) or 0)
            )
            self.allow_concurrent_gpu = bool(config.get("llm_concurrent_gpu", False))
            self._arm_idle_timer_locked()

    def register_stt(self, transcriber):
        """Track the active Transcriber and unload any stale earlier one."""
        old = None
        with self._cond:
            prev = self._stt_ref() if self._stt_ref is not None else None
            if prev is not None and prev is not transcriber:
                old = prev
            self._stt_ref = weakref.ref(transcriber) if transcriber is not None else None
        if old is not None and hasattr(old, "unload"):
            try:
                old.unload()
            except Exception as e:
                _log.debug("error unloading previous STT instance: %s", e)

    def register_llm(self, llm):
        """Track the active LocalLLM and unload any stale earlier one."""
        old = None
        with self._cond:
            prev = self._llm_ref() if self._llm_ref is not None else None
            if prev is not None and prev is not llm:
                old = prev
            self._llm_ref = weakref.ref(llm) if llm is not None else None
        if old is not None and hasattr(old, "unload"):
            try:
                old.unload()
            except Exception as e:
                _log.debug("error unloading previous LLM instance: %s", e)

    def _current_stt(self):
        return self._stt_ref() if self._stt_ref is not None else None

    def _current_llm(self):
        return self._llm_ref() if self._llm_ref is not None else None

    def reclaim_for_stt(self, need_vram_mb: int = 0, need_ram_mb: int = 0) -> bool:
        """Unload an idle/resident LLM if sequential GPU scheduling or tight
        VRAM/RAM headroom demands it before speech inference starts."""
        llm = self._current_llm()
        if llm is None or not getattr(llm, "healthy", lambda: False)():
            return False

        unloaded = False
        reason = None
        is_ollama = getattr(llm, "backend", None) == "ollama"
        if (
            not self.allow_concurrent_gpu
            and getattr(llm, "uses_gpu", lambda: True)()
            and not is_ollama
        ):
            reason = "sequential GPU priority for speech recognition"
        else:
            _, _, _, _, v_free, _, _ = hardware.get_gpu_info()
            _, ram_avail = hardware.get_system_memory()
            min_vram = (need_vram_mb + 768) if is_ollama else (need_vram_mb + 256)
            if v_free and v_free < min_vram and (is_ollama or need_vram_mb):
                reason = f"free VRAM tight ({v_free} MiB < {min_vram} MiB)"
            elif need_ram_mb and ram_avail and ram_avail < need_ram_mb + 512:
                reason = f"free RAM tight ({ram_avail} MiB < {need_ram_mb + 512} MiB)"

        if reason and hasattr(llm, "unload"):
            _log.info("preempting local LLM (%s)", reason)
            try:
                llm.unload()
                with self._cond:
                    self.preemptions += 1
                unloaded = True
            except Exception as e:
                _log.debug("LLM preempt unload failed: %s", e)
        gc.collect()
        return unloaded

    def check_ram_headroom(self, model_name: str, device: str) -> tuple[bool, int, str]:
        """Verify estimated model RAM fits inside configured/system limits."""
        if self.max_ram_mb <= 0:
            return True, 0, ""
        need_mb = hardware.estimate_model_ram_mb(model_name)
        rss_mb, _ = get_process_memory_mb()
        if device == "cpu" and need_mb > self.max_ram_mb:
            return (
                False,
                need_mb,
                f"model '{model_name}' needs ~{need_mb} MiB RAM (limit {self.max_ram_mb} MiB)",
            )
        rss_need = need_mb if device == "cpu" else need_mb // 2
        if rss_mb and rss_mb + rss_need > self.max_ram_mb * 1.25:
            _log.warning("process RSS (%d MiB) near max_ram_mb (%d MiB)", rss_mb, self.max_ram_mb)
        return True, need_mb, ""

    @contextmanager
    def speech_turn(self, need_vram_mb: int = 0, wait_llm_timeout: float = 10.0):
        """Acquire high-priority inference turn for speech recognition."""
        deadline = time.monotonic() + wait_llm_timeout
        with self._cond:
            self._stt_waiting += 1
            try:
                while not self.allow_concurrent_gpu and self._llm_active:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        _log.warning("speech priority timeout waiting for active LLM turn")
                        break
                    self._cond.wait(timeout=min(rem, 0.1))
            finally:
                self._stt_waiting -= 1
            self._stt_active += 1
            self._gpu_owner = "stt"
            self.stt_runs += 1
            self._cancel_idle_timer_locked()

        try:
            self.reclaim_for_stt(need_vram_mb=need_vram_mb)
            yield
        finally:
            with self._cond:
                self._stt_active = max(0, self._stt_active - 1)
                if self._stt_active == 0 and not self._llm_active:
                    self._gpu_owner = None
                self._last_activity = time.monotonic()
                self._arm_idle_timer_locked()
                self._cond.notify_all()

    @contextmanager
    def llm_turn(self, timeout: float = 4.0, gpu_needed: bool = True):
        """Acquire lower-priority turn for local LLM inference.

        Yields True when granted, or False when speech holds or requests
        priority past ``timeout`` so callers yield cleanly.
        """
        deadline = time.monotonic() + max(0.0, float(timeout))
        acquired = False
        with self._cond:
            while True:
                blocked = (
                    (not self.allow_concurrent_gpu and gpu_needed
                     and (self._stt_active > 0 or self._stt_waiting > 0))
                    or self._llm_active
                )
                if not blocked:
                    self._llm_active = True
                    if gpu_needed:
                        self._gpu_owner = "llm"
                    self.llm_runs += 1
                    self._cancel_idle_timer_locked()
                    acquired = True
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(rem, 0.1))

        if not acquired:
            yield False
            return

        try:
            yield True
        finally:
            with self._cond:
                self._llm_active = False
                if self._gpu_owner == "llm":
                    self._gpu_owner = "stt" if self._stt_active > 0 else None
                self._last_activity = time.monotonic()
                self._arm_idle_timer_locked()
                self._cond.notify_all()

    def _cancel_idle_timer_locked(self):
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _arm_idle_timer_locked(self):
        self._cancel_idle_timer_locked()
        delay = self.idle_unload_seconds
        if delay <= 0:
            return
        timer = threading.Timer(delay, self._on_idle_timeout)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _on_idle_timeout(self):
        with self._cond:
            if self.idle_unload_seconds <= 0:
                return
            if self._stt_active > 0 or self._llm_active:
                return
            elapsed = time.monotonic() - self._last_activity
            if elapsed + 0.05 < self.idle_unload_seconds:
                self._arm_idle_timer_locked()
                return
        self.unload_all(reason="idle_timeout")

    def unload_all(self, reason: str = "manual"):
        with self._cond:
            self._cancel_idle_timer_locked()
        llm = self._current_llm()
        stt = self._current_stt()
        unloaded_any = False
        for obj in (llm, stt):
            if obj is not None and hasattr(obj, "unload"):
                try:
                    obj.unload()
                    unloaded_any = True
                except Exception as e:
                    _log.debug("unload failed (%s): %s", reason, e)
        if unloaded_any:
            _log.info("unloaded idle models (%s)", reason)
        gc.collect()

    def snapshot(self) -> dict:
        """Collect current VRAM, system RAM, process RSS, and model residency."""
        ram_total, ram_avail = hardware.get_system_memory()
        gpu_ok, gpu_name, v_tot, v_used, v_free, _, _ = hardware.get_gpu_info()
        rss_mb, priv_mb = get_process_memory_mb()
        stt = self._current_stt()
        llm = self._current_llm()
        with self._cond:
            owner = self._gpu_owner
            stt_runs = self.stt_runs
            llm_runs = self.llm_runs
            preemptions = self.preemptions
        return {
            "process_rss_mb": rss_mb,
            "process_private_mb": priv_mb,
            "ram_total_mb": ram_total,
            "ram_available_mb": ram_avail,
            "max_ram_mb": self.max_ram_mb,
            "gpu_detected": gpu_ok,
            "gpu_name": gpu_name,
            "vram_total_mb": v_tot,
            "vram_used_mb": v_used,
            "vram_free_mb": v_free,
            "max_vram_mb": self.max_vram_mb,
            "stt_loaded": bool(stt and getattr(stt, "loaded", False)),
            "stt_model": getattr(stt, "model_name", None) if stt else None,
            "stt_device": getattr(stt, "active_device", None) if stt else None,
            "stt_compute_type": getattr(stt, "active_compute_type", None) if stt else None,
            "llm_loaded": bool(llm and getattr(llm, "healthy", lambda: False)()),
            "llm_backend": getattr(llm, "backend", None) if llm else None,
            "gpu_owner": owner,
            "allow_concurrent_gpu": self.allow_concurrent_gpu,
            "stt_runs": stt_runs,
            "llm_runs": llm_runs,
            "preemptions": preemptions,
        }
