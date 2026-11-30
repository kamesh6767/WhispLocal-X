# WhispLocal X — Hardware & Runtime Environment Audit

**Target System:** Private Personal Windows 11 Workstation / Laptop
**Audit Date:** 2026-11-30

---

## 1. Verified Host Hardware

| Component | Measured Specification | Notes |
|---|---|---|
| **OS** | Windows 11 (`Windows-11-10.0.26300-SP0`, AMD64) | 64-bit |
| **CPU** | AMD Ryzen 7 7435HS | 8 physical cores / 16 logical threads (`os.cpu_count() == 16`) |
| **System RAM** | 15.82 GiB total (~4.17 GiB free at idle audit time, 73% load) | Budget requires strict single-resident model management |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU | Ada Lovelace (`sm_89`, Compute Capability 8.9) |
| **GPU VRAM** | 8188 MiB total (~6502 MiB free / 1455 MiB used by desktop & display) | Supports FP16, BF16, INT8, INT8_FP16 Tensor Cores |
| **NVIDIA Driver** | 596.36 (reports CUDA 13.2 driver API via `nvidia-smi`) | WDDM driver model |

---

## 2. Python & Inference Stack (`venv`)

| Package | Installed Version | Role | Status |
|---|---|---|---|
| Python | 3.13.5 (AMD64) | Runtime | Active in `venv\` |
| `faster-whisper` | 1.2.1 | Whisper inference + Silero VAD v6 | CUDA FP16/INT8 verified with cuBLAS 12 discovery + CPU INT8 |
| `ctranslate2` | 4.9.1 | Transformer inference engine | `get_cuda_device_count() == 1`, ships `cudnn64_9.dll` (266 KB) & `libiomp5md.dll` |
| `onnxruntime` | 1.32.0 | Silero VAD / ONNX LLM | Providers: `['AzureExecutionProvider', 'CPUExecutionProvider']` (CPU only) |
| `sounddevice` | 0.5.5 | PortAudio capture | 4 HostAPIs, 8 input entries |
| `numpy` | 2.4.6 | Audio arrays & resampling | Installed |
| `keyboard` | 0.13.5 | Global hotkeys & `SendInput` | Installed |
| `pyperclip` | 1.11.0 | Clipboard read/write | Installed |
| `pystray` / `Pillow` | 0.19.5 / 12.3.0 | Tray UI | Installed |
| `websockets` | 17.4 | Local browser bridge (`127.0.0.1:48918`) | Installed |
| `comtypes` | 1.5.0 | Win32 UI Automation | Installed |
| `pytest` / `ruff` | Not in `venv` (`pytest 9.1.1` in `D:\ANACONDA`) | Dev/test tools | Install / align dev env carefully |

---

## 3. CUDA & CTranslate2 Compatibility Findings

### Critical Runtime Gap Discovered
1. **Driver & Device Detection:** `ctranslate2.get_cuda_device_count()` returns `1`, and `ctranslate2.get_supported_compute_types("cuda")` reports:
   `['bfloat16', 'float16', 'float32', 'int8', 'int8_bfloat16', 'int8_float16', 'int8_float32']`.
2. **System CUDA Toolkit Check:** `C:\Program Files\NVIDIA GPU Computing Toolkit` does **not** exist. `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` are **not** installed in `venv`.
3. **Failure Mode When Naively Calling `device="cuda"`:**
   - `WhisperModel("base", device="cuda", compute_type="float16", local_files_only=True)` **succeeds silently** during model construction.
   - Calling `model.transcribe(...)` immediately raises:
     `RuntimeError: Library cublas64_12.dll is not found or cannot be loaded`.
4. **Verification With cuBLAS 12 DLLs:**
   - Ollama's installation (`C:\Users\notso\AppData\Local\Programs\Ollama\lib\ollama\cuda_v12\`) contains `cublas64_12.dll`, `cublasLt64_12.dll`, and `cudart64_12.dll`.
   - When `cublasLt64_12.dll` and `cublas64_12.dll` are added to `PATH` and loaded prior to inference, CTranslate2 4.9.1 (`ctranslate2.dll` + bundled `cudnn64_9.dll`) **successfully executes real CUDA `float16`, `int8_float16`, and `int8` transcriptions** (including with `vad_filter=True`).
   - **Important:** `os.add_dll_directory()` alone was insufficient for CTranslate2's dynamic load of `cublas64_12.dll`; updating `PATH` and/or preloading via `ctypes.WinDLL` (plus installing `nvidia-cublas-cu12` in `venv` or discovering valid CUDA 12 runtime directories) is required, AND the runtime engine must perform a real tiny encode/smoke verification rather than trusting `get_cuda_device_count() > 0` alone.

---

## 4. Audio Input Hardware Audit

Observed `sounddevice` input devices across HostAPIs:

| Index | HostAPI | Channels | Default Rate | 16 kHz Open? | Native Open? | Device Name |
|---|---|---|---|---|---|---|
| `[0]` | MME | 2 | 44100 Hz | OK | OK | `Microsoft Sound Mapper - Input` (Virtual mapper) |
| `[1]` | MME | 2 | 44100 Hz | OK | OK | `Microphone Array (Realtek(R) Au` (31-char truncated) |
| `[2]` | MME | 2 | 44100 Hz | OK | OK | `Virtual Mic (Virtual Mic for Au` (31-char truncated) |
| `[6]` | DirectSound | 2 | 44100 Hz | OK | OK | `Primary Sound Capture Driver` (Virtual mapper) |
| `[7]` | DirectSound | 2 | 44100 Hz | OK | OK | `Microphone Array (Realtek(R) Audio)` |
| `[8]` | DirectSound | 2 | 44100 Hz | OK | OK | `Virtual Mic (Virtual Mic for AudioRelay)` |
| `[14]` | Windows WASAPI | 2 | 48000 Hz | **FAIL (`-9997`)** | OK | `Microphone Array (Realtek(R) Audio)` |
| `[15]` | Windows WASAPI | 2 | 48000 Hz | **FAIL (`-9997`)** | OK | `Virtual Mic (Virtual Mic for AudioRelay)` |

### Key Audio Findings
- Windows WASAPI devices (`[14]`, `[15]`) reject `16000 Hz` (`PaErrorCode -9997`) and must run at `48000 Hz` with anti-aliased `48 kHz -> 16 kHz` downsampling.
- MME truncates names at 31 chars and exposes virtual aliases such as `[0]` (`Microsoft Sound Mapper - Input`), so `whisp/audio.py` excludes mappers and prefers `WASAPI > DirectSound > MME`.

---

## 5. Local LLM & VRAM Resource Budget

- **Ollama Installed:** `C:\Users\notso\AppData\Local\Programs\Ollama\ollama.exe`
- **Local Model Present:** `qwen3.5:4b` (3.3 GB on disk)
- **Cached Whisper Model:** `Systran/faster-whisper-base` (`%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-base`)
- **VRAM Budget (~6.5 GiB free on RTX 4060 8 GiB):**
  - `base` CUDA `float16`: **+243 MiB** VRAM (`int8_float16`: **+97 MiB**)
  - Estimated larger models: `small` FP16 (~0.6–0.8 GiB), `medium` FP16 (~1.6–1.9 GiB), `large-v3-turbo` FP16 (~1.7–2.1 GiB) / INT8_FP16 (~1.0–1.3 GiB), `large-v3` FP16 (~3.1–3.5 GiB) / INT8_FP16 (~1.8–2.2 GiB).
  - Running `qwen3.5:4b` (~3.5–4.5 GiB VRAM with context) **concurrently** with `large-v3` / `medium` FP16 risks exceeding the ~6.5 GiB free VRAM budget and spilling to Windows shared GPU memory (system RAM, where only ~4.2 GiB is currently free).
  - Therefore, **STT must hold GPU priority**, and local LLM execution should be **sequentially scheduled** (with configurable idle unload / `keep_alive` / CPU fallback when VRAM is tight).
