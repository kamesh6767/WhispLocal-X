# Changelog

## 1.0.0 — 2026-11-30

Initial release of **WhispLocal X** — a GPU-first, locally running AI voice assistant for Windows by Kamesh.

### Highlights

- **GPU-first speech recognition (`whisp/hardware.py`, `whisp/transcriber.py`):** Automatically probes NVIDIA GPUs, VRAM capacity, CTranslate2 CUDA compatibility, and CUDA 12 `cublas64_12.dll` / `cublasLt64_12.dll` runtime libraries; executes faster-whisper on **CUDA FP16** (with **CUDA `int8_float16`** for constrained VRAM and automatic **CPU INT8** fallback capped to physical cores).
- **Real-time audio & Silero VAD pipeline (`whisp/audio.py`, `whisp/vad.py`):** Native-rate capture (`48 kHz` WASAPI / `44.1 kHz` DirectSound) with physical microphone deduplication, Blackman-windowed sinc anti-aliased resampling, 3:1 integer decimation fast path, live microphone switching, DC removal, and Silero VAD v6 pre-filtering.
- **Resource & VRAM arbitration (`whisp/resources.py`):** Tracks live GPU VRAM, system RAM, and process RSS, prevents duplicate speech/LLM model loads, enforces configurable memory budgets and idle unloading, and schedules speech recognition ahead of local LLM jobs.
- **Low-latency Windows integration (`whisp/app.py`, `whisp/chords.py`, `whisp/inject.py`, `whisp/appcontext.py`):** Non-blocking keyboard hook queue with `GetAsyncKeyState` chord recovery, target-window & password-field verification, hotkey-release gating before `Ctrl+V`, `GetClipboardSequenceNumber()` clipboard restoration, and Unicode `SendInput` typing mode.
- **Voice control, styles, snippets & local Ollama (`whisp/commands.py`, `whisp/editing.py`, `whisp/locallm.py`):** App-aware formatting presets, multilingual & Tamil-English code-switching support, deterministic voice commands & inline editing rules, and local-only loopback Ollama (`127.0.0.1:11434`), GGUF, and ONNX writing modes (grammar, rewrite, summarize, professional, technical, code cleanup).
- **Desktop UI, history & packaging (`whisp/overlay.py`, `whisp/settings.py`, `whisp/tray.py`, `whisp/history.py`, `packaging/`):** Dark pill overlay with live partial previews, **Settings → Engine & Status** GPU/VRAM/mic telemetry, BM25 history search + latency/RTF stats, DPAPI encrypted last-take recovery, rotating `whisp.log`, and standalone PyInstaller build with `--self-test`.
