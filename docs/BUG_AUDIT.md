# WhispLocal X — Engineering Reliability & Edge-Case Notes

**Scope:** Architecture hardening across all 16 runtime execution paths (`whisp/*.py`, `packaging/*`, `tests/*.py`) on Windows 11 (AMD Ryzen 7 + NVIDIA RTX 4060 Laptop GPU, 16 GB RAM).

---

## Key Engineering Hazards Addressed

### Core Pipeline & Audio Reliability
1. **Non-Blocking Windows `WH_KEYBOARD_LL` Hook Dispatch (`whisp/app.py`, `whisp/chords.py`):** Hook callbacks update state and enqueue transitions to a dedicated controller worker so Windows never drops low-level hooks under I/O latency. `ChordMatcher` reconciles physical modifier state via Win32 `GetAsyncKeyState` if focus transitions or UAC dialogs swallow key-up events.
2. **Physical Microphone Deduplication (`whisp/audio.py`, `whisp/settings.py`):** `scan_mics()` excludes virtual Windows audio mappers (`Microsoft Sound Mapper`, `Primary Sound Capture Driver`) and 31-char truncated MME aliases, resolving physical hardware in strict HostAPI priority (`WASAPI > DirectSound > MME`).
3. **Race-Free `Recorder.stop()` & Exception Rollback (`whisp/audio.py`, `whisp/app.py`):** Halts and closes the PortAudio stream before draining buffered `_frames`, and cleans up partial stream/key/overlay state cleanly if startup fails.
4. **Anti-Aliased Resampling (`whisp/audio.py`):** Replaces naive linear interpolation with a 3:1 integer decimation fast path (`48 kHz -> 16 kHz`) and Blackman-windowed sinc FIR resampling for arbitrary native sample rates.
5. **DC-Removed RMS & Silero VAD Filtering (`whisp/vad.py`, `whisp/audio.py`):** Subtracts DC bias before RMS gating and applies Silero VAD v6 (`CPUExecutionProvider`) speech segmentation to prevent background-hum hallucinations while preserving quiet/short commands.

### Hardware, GPU Acceleration & Language Support
6. **CUDA 12 Runtime Discovery & Fallback (`whisp/hardware.py`, `whisp/transcriber.py`):** Detects NVIDIA GPUs, locates CUDA 12 `cublas64_12.dll` / `cublasLt64_12.dll`, verifies actual CTranslate2 CUDA inference with a smoke pass (`float16`, `int8_float16`, `int8`), and falls back automatically to **CPU INT8** (capped to physical cores to avoid SMT slowdown) if CUDA init or execution fails.
7. **Duplicate-Model Prevention & Sequential GPU Arbitration (`whisp/resources.py`):** Explicitly unloads and garbage-collects idle or replaced models, honors configurable VRAM/RAM limits, and ensures speech recognition always takes GPU priority over local LLM tasks.
8. **Tamil & Indic Code-Switching Safety (`whisp/transcriber.py`, `whisp/cleanup.py`, `whisp/styles.py`, `whisp/history.py`):** Handles Unicode combining marks (`Mn`/`Mc`) across regex word boundaries, terminal punctuation checks, and tokenization, and prioritizes user vocabulary hotwords for mixed English-Tamil technical speech.

### Delivery, Commands, Memory & Lifecycle Safety
9. **Foreground Target & Hotkey Release Gating (`whisp/app.py`, `whisp/inject.py`, `whisp/appcontext.py`):** Re-checks the foreground window and password-field state at delivery time and waits for active hotkey keys to release before sending synthetic `Ctrl+V`.
10. **Clipboard Sequence Guard (`whisp/inject.py`, `whisp/editing.py`):** Preserves non-text clipboard items, verifies `GetClipboardSequenceNumber()` before restoring, retries transient `OpenClipboard` contention, and always clears `SENTINEL`.
11. **Voice Command Repair & Screenshot Safety (`whisp/commands.py`, `whisp/transcriber.py`):** Prevents unsafe single-word fuzzy rewrites into clipboard actions, supports `"in spotify"`, `"enter"`, `"open new tab"`, duplicate command halves, in-segment Whisper phrase-loop collapse, and automatic creation/discovery of `~/Pictures` or `~/OneDrive/Pictures` for screenshots.
12. **Loopback-Only Ollama & Resource Safety (`whisp/locallm.py`, `whisp/editing.py`):** Restricts Ollama HTTP calls strictly to loopback addresses (`127.0.0.1` / `localhost` / `::1`) and supports grammar, rewrite, summarize, professional, technical, and code-dictation writing modes.
13. **COM Release, Timer Cancellation, Clean Shutdown & Thread-Safe UI (`whisp/volume.py`, `whisp/appcontext.py`, `whisp/app.py`, `whisp/settings.py`, `whisp/history.py`):** Releases Win32 COM pointers, cancels take-limit timers on stop/abort/quit, trims `history.jsonl` atomically, offloads heavy reloads from the tkinter UI thread, guards numeric spinbox inputs, and performs clean shutdown in `App.quit()`.
