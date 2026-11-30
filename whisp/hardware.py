"""Hardware capability detection and speech-backend selection.

Detects NVIDIA GPU, VRAM capacity/usage, CUDA + cuBLAS 12 runtime readiness,
CTranslate2 compute-type compatibility, physical/logical CPU cores, and
system RAM. Never assumes CUDA inference works solely because an NVIDIA GPU
or driver is present.
"""
from __future__ import annotations

import ctypes
import glob
import os
import platform
import subprocess
import sys
from ctypes import wintypes
from dataclasses import dataclass

from logsetup import get_logger

_log = get_logger("hardware")

# Approximate VRAM footprint (MiB, including CTranslate2 workspace) for
# faster-whisper models on CUDA. Used for VRAM-aware compute selection and
# resource budgeting.
MODEL_VRAM_MB = {
    "tiny": {"float16": 220, "int8_float16": 150, "int8": 150},
    "tiny.en": {"float16": 220, "int8_float16": 150, "int8": 150},
    "base": {"float16": 320, "int8_float16": 200, "int8": 200},
    "base.en": {"float16": 320, "int8_float16": 200, "int8": 200},
    "small": {"float16": 750, "int8_float16": 450, "int8": 450},
    "small.en": {"float16": 750, "int8_float16": 450, "int8": 450},
    "distil-small.en": {"float16": 550, "int8_float16": 350, "int8": 350},
    "medium": {"float16": 1900, "int8_float16": 1150, "int8": 1150},
    "medium.en": {"float16": 1900, "int8_float16": 1150, "int8": 1150},
    "distil-medium.en": {"float16": 1100, "int8_float16": 700, "int8": 700},
    "large-v1": {"float16": 3500, "int8_float16": 2000, "int8": 2000},
    "large-v2": {"float16": 3500, "int8_float16": 2000, "int8": 2000},
    "large-v3": {"float16": 3500, "int8_float16": 2000, "int8": 2000},
    "large": {"float16": 3500, "int8_float16": 2000, "int8": 2000},
    "distil-large-v2": {"float16": 1900, "int8_float16": 1150, "int8": 1150},
    "distil-large-v3": {"float16": 1900, "int8_float16": 1150, "int8": 1150},
    "distil-large-v3.5": {"float16": 1900, "int8_float16": 1150, "int8": 1150},
    "large-v3-turbo": {"float16": 2100, "int8_float16": 1250, "int8": 1250},
    "turbo": {"float16": 2100, "int8_float16": 1250, "int8": 1250},
}

MODEL_RAM_MB = {
    "tiny": 260,
    "tiny.en": 260,
    "base": 380,
    "base.en": 380,
    "small": 750,
    "small.en": 750,
    "distil-small.en": 550,
    "medium": 1600,
    "medium.en": 1600,
    "distil-medium.en": 950,
    "large-v1": 2800,
    "large-v2": 2800,
    "large-v3": 2800,
    "large": 2800,
    "distil-large-v2": 1500,
    "distil-large-v3": 1500,
    "distil-large-v3.5": 1500,
    "large-v3-turbo": 1600,
    "turbo": 1600,
}

_VALID_CPU_TYPES = ("int8", "int8_float32", "float32")
_VALID_CUDA_TYPES = ("float16", "int8_float16", "int8", "bfloat16", "float32")
_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_DLL_HANDLES = []
_DLL_DIRS_ADDED = set()


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


@dataclass
class HardwareProfile:
    os_name: str
    cpu_name: str
    physical_cores: int
    logical_cores: int
    ram_total_mb: int
    ram_available_mb: int
    nvidia_gpu_detected: bool
    gpu_name: str | None
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    driver_version: str | None
    compute_capability: str | None
    cuda_device_count: int
    cuda_compute_types: tuple[str, ...]
    cpu_compute_types: tuple[str, ...]
    cuda_runtime_ready: bool
    cuda_dll_dir: str | None
    cuda_status_reason: str

    def summary_dict(self):
        return {
            "os": self.os_name,
            "cpu": self.cpu_name,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "gpu_name": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "vram_used_mb": self.vram_used_mb,
            "vram_free_mb": self.vram_free_mb,
            "driver_version": self.driver_version,
            "compute_capability": self.compute_capability,
            "cuda_runtime_ready": self.cuda_runtime_ready,
            "cuda_status_reason": self.cuda_status_reason,
        }


def get_system_memory():
    """Return (total_mb, available_mb) physical system RAM."""
    if sys.platform == "win32":
        try:
            ms = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return (
                    int(ms.ullTotalPhys // (1024 * 1024)),
                    int(ms.ullAvailPhys // (1024 * 1024)),
                )
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        avail = os.sysconf("SC_AVPHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_sz // (1024 * 1024)), int(avail * page_sz // (1024 * 1024))
    except Exception:
        return 0, 0


def _windows_physical_cores():
    """Count physical CPU cores via Win32 GetLogicalProcessorInformation."""
    if sys.platform != "win32":
        return 0
    try:
        class _SLPI(ctypes.Structure):
            _fields_ = [
                ("ProcessorMask", ctypes.c_size_t),
                ("Relationship", ctypes.c_int),
                ("Reserved", ctypes.c_uint64 * 2),
            ]

        k32 = ctypes.windll.kernel32
        buf_len = wintypes.DWORD(0)
        k32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
        if not buf_len.value:
            return 0
        count = buf_len.value // ctypes.sizeof(_SLPI)
        arr = (_SLPI * count)()
        if not k32.GetLogicalProcessorInformation(arr, ctypes.byref(buf_len)):
            return 0
        actual = buf_len.value // ctypes.sizeof(_SLPI)
        # RelationProcessorCore == 0
        cores = sum(1 for i in range(actual) if arr[i].Relationship == 0)
        return cores
    except Exception:
        return 0


def get_cpu_info():
    """Return (cpu_name, physical_cores, logical_cores)."""
    logical = os.cpu_count() or 4
    physical = _windows_physical_cores()
    if physical <= 0:
        physical = max(1, logical // 2) if logical >= 4 else logical
    name = platform.processor() or platform.machine() or "CPU"
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                if val and str(val).strip():
                    name = str(val).strip()
        except Exception:
            pass
    return name, physical, logical


def get_gpu_info():
    """Query NVIDIA GPU via nvidia-smi. Never raises.

    Returns (detected, name, total_mb, used_mb, free_mb, driver, compute_cap).
    """
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,"
                "driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return False, None, 0, 0, 0, None, None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 6:
            return False, None, 0, 0, 0, None, None
        return (
            True,
            parts[0] or None,
            int(float(parts[1])),
            int(float(parts[2])),
            int(float(parts[3])),
            parts[4] or None,
            parts[5] or None,
        )
    except Exception:
        return False, None, 0, 0, 0, None, None


def _candidate_cuda_dirs():
    """Directories on Windows that may contain CUDA 12 cuBLAS runtime DLLs."""
    seen = []

    def _add(p):
        if p and os.path.isdir(p) and p not in seen:
            seen.append(p)

    # 1. Python site-packages wheels (nvidia-cublas-cu12, nvidia-cudnn-cu12, torch, ctranslate2)
    for base in list(sys.path):
        if not base or not os.path.isdir(base):
            continue
        _add(os.path.join(base, "nvidia", "cublas", "bin"))
        _add(os.path.join(base, "nvidia", "cudnn", "bin"))
        _add(os.path.join(base, "nvidia", "cuda_runtime", "bin"))
        _add(os.path.join(base, "ctranslate2"))
        _add(os.path.join(base, "torch", "lib"))

    # 2. Frozen PyInstaller bundle directory
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        _add(meipass)
        _add(os.path.join(meipass, "nvidia", "cublas", "bin"))

    # 3. Environment CUDA_PATH / CUDA_PATH_V12_*
    for k, v in os.environ.items():
        if k.upper().startswith("CUDA_PATH"):
            _add(os.path.join(v, "bin"))

    # 4. Standard NVIDIA CUDA Toolkit v12.* installation
    for p in sorted(
        glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*\bin"),
        reverse=True,
    ):
        _add(p)

    # 5. Local Ollama CUDA 12 runtime (frequently present on Windows AI desktops)
    local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
    _add(os.path.join(local_app, "Programs", "Ollama", "lib", "ollama", "cuda_v12"))
    return seen


def prepare_cuda_runtime():
    """Ensure CUDA 12 cuBLAS DLLs are discoverable and loadable on Windows.

    Returns (ready, dll_dir, reason).
    """
    if sys.platform != "win32":
        for lib in ("libcublas.so.12", "libcublas.so"):
            try:
                ctypes.CDLL(lib)
                return True, None, "CUDA cuBLAS loaded from system library path"
            except OSError:
                continue
        return False, None, "libcublas.so.12 not found"

    # First check default Windows DLL search path.
    try:
        _DLL_HANDLES.append(ctypes.WinDLL("cublasLt64_12.dll"))
        _DLL_HANDLES.append(ctypes.WinDLL("cublas64_12.dll"))
        return True, None, "cuBLAS 12 loaded from system PATH"
    except OSError:
        pass

    for d in _candidate_cuda_dirs():
        cublas = os.path.join(d, "cublas64_12.dll")
        cublas_lt = os.path.join(d, "cublasLt64_12.dll")
        if not (os.path.exists(cublas) and os.path.exists(cublas_lt)):
            continue
        try:
            if d not in _DLL_DIRS_ADDED and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
                _DLL_DIRS_ADDED.add(d)
            cur_path = os.environ.get("PATH", "")
            if d.lower() not in cur_path.lower():
                os.environ["PATH"] = d + os.pathsep + cur_path
            _DLL_HANDLES.append(ctypes.WinDLL(cublas_lt))
            _DLL_HANDLES.append(ctypes.WinDLL(cublas))
            return True, d, f"cuBLAS 12 loaded from {d}"
        except OSError as e:
            _log.debug("candidate CUDA dir %s failed to load: %s", d, e)
            continue

    return False, None, "cublas64_12.dll not found (install nvidia-cublas-cu12 or CUDA 12)"


def probe_hardware():
    """Inspect CPU, RAM, NVIDIA GPU, CTranslate2, and CUDA runtime readiness."""
    cpu_name, phys, logi = get_cpu_info()
    ram_total, ram_avail = get_system_memory()
    gpu_ok, gpu_name, v_tot, v_used, v_free, drv, cap = get_gpu_info()

    cuda_count = 0
    cpu_types: tuple[str, ...] = ("int8", "float32")
    cuda_types: tuple[str, ...] = ()
    ct2_err = None
    try:
        import ctranslate2
        cuda_count = int(ctranslate2.get_cuda_device_count())
        cpu_types = tuple(sorted(ctranslate2.get_supported_compute_types("cpu")))
        if cuda_count > 0:
            cuda_types = tuple(sorted(ctranslate2.get_supported_compute_types("cuda")))
    except Exception as e:
        ct2_err = str(e)

    cuda_ready = False
    dll_dir = None
    if ct2_err:
        reason = f"CTranslate2 error: {ct2_err}"
    elif cuda_count <= 0:
        reason = "No CUDA device exposed by CTranslate2"
    elif not cuda_types:
        reason = "No supported CUDA compute types reported by CTranslate2"
    else:
        dll_ok, dll_dir, dll_msg = prepare_cuda_runtime()
        if dll_ok:
            cuda_ready = True
            reason = dll_msg
        else:
            reason = dll_msg

    return HardwareProfile(
        os_name=platform.platform(),
        cpu_name=cpu_name,
        physical_cores=phys,
        logical_cores=logi,
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        nvidia_gpu_detected=gpu_ok or cuda_count > 0,
        gpu_name=gpu_name,
        vram_total_mb=v_tot,
        vram_used_mb=v_used,
        vram_free_mb=v_free,
        driver_version=drv,
        compute_capability=cap,
        cuda_device_count=cuda_count,
        cuda_compute_types=cuda_types,
        cpu_compute_types=cpu_types,
        cuda_runtime_ready=cuda_ready,
        cuda_dll_dir=dll_dir,
        cuda_status_reason=reason,
    )


def recommended_cpu_threads(profile: HardwareProfile | None, configured: int = 0) -> int:
    """Optimal CPU thread count: honor explicit config, else physical cores
    capped at 8 (avoids SMT oversubscription slowdown observed on Ryzen 7)."""
    if configured and configured > 0:
        return int(configured)
    phys = profile.physical_cores if profile else (os.cpu_count() or 4)
    return max(1, min(int(phys), 8))


def estimate_model_vram_mb(model_name: str, compute_type: str = "float16") -> int:
    key = (model_name or "base").strip().lower()
    entry = MODEL_VRAM_MB.get(key)
    if entry:
        return entry.get(compute_type, entry.get("float16", 1000))
    return 1500


def estimate_model_ram_mb(model_name: str) -> int:
    key = (model_name or "base").strip().lower()
    return MODEL_RAM_MB.get(key, 1200)


def select_backend(
    profile: HardwareProfile,
    requested_backend: str = "auto",
    requested_compute: str = "auto",
    model_name: str = "base",
    max_vram_mb: int = 0,
) -> tuple[str, str, str]:
    """Choose (device, compute_type, reason) given hardware capabilities and config."""
    req_b = (requested_backend or "auto").strip().lower()
    req_c = (requested_compute or "auto").strip().lower()

    if req_b == "cpu":
        ct = req_c if req_c in profile.cpu_compute_types else (
            "int8" if "int8" in profile.cpu_compute_types else "float32"
        )
        return "cpu", ct, "configured CPU backend"

    if profile.cuda_runtime_ready:
        if req_c != "auto" and req_c in profile.cuda_compute_types:
            return "cuda", req_c, f"CUDA {req_c} ({profile.cuda_status_reason})"

        free_mb = profile.vram_free_mb
        if max_vram_mb and max_vram_mb > 0:
            free_mb = min(free_mb, int(max_vram_mb)) if free_mb > 0 else int(max_vram_mb)
        need_fp16 = estimate_model_vram_mb(model_name, "float16")
        need_int8 = estimate_model_vram_mb(model_name, "int8_float16")

        if "float16" in profile.cuda_compute_types and (free_mb == 0 or free_mb >= need_fp16 + 256):
            return "cuda", "float16", f"CUDA FP16 selected ({free_mb} MiB VRAM free)"
        if "int8_float16" in profile.cuda_compute_types and (
            free_mb == 0 or free_mb >= need_int8 + 192
        ):
            return "cuda", "int8_float16", f"CUDA INT8_FP16 selected ({free_mb} MiB VRAM free)"
        if "int8" in profile.cuda_compute_types and (free_mb == 0 or free_mb >= need_int8 + 192):
            return "cuda", "int8", f"CUDA INT8 selected ({free_mb} MiB VRAM free)"

        if req_b == "cuda":
            fallback_ct = (
                "int8_float16" if "int8_float16" in profile.cuda_compute_types else "float16"
            )
            return "cuda", fallback_ct, f"CUDA forced ({free_mb} MiB VRAM free)"
        return (
            "cpu",
            "int8" if "int8" in profile.cpu_compute_types else "float32",
            f"insufficient free VRAM ({free_mb} MiB free for {model_name}); using CPU INT8",
        )

    ct = req_c if req_c in profile.cpu_compute_types else (
        "int8" if "int8" in profile.cpu_compute_types else "float32"
    )
    return "cpu", ct, f"CPU fallback ({profile.cuda_status_reason})"
