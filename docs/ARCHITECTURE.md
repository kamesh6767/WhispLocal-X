# WhispLocal X — Architecture & Execution Paths

## 1. End-to-End Runtime Pipeline

```text
[Global Keyboard Hook Thread] ──(non-blocking Queue)──▶ [Recorder Controller Thread]
                                                             │
       ┌─────────────────────────────────────────────────────┘
       ▼
 [Audio Capture & Silero VAD] (whisp/audio.py, whisp/vad.py)
  • HostAPI-aware physical microphone resolution (WASAPI > DirectSound > MME)
  • Anti-aliased Blackman-sinc / 3:1 decimation float32 -> 16 kHz resampling
  • DC offset removal + Silero VAD v6 speech segmentation & short-clip guard
       │
       ▼
 [Hardware & Resource Manager] (whisp/hardware.py, whisp/resources.py)
  • Probes NVIDIA GPU, VRAM, CPU physical cores, and system RAM
  • Locates CUDA 12 cuBLAS DLLs & verifies CTranslate2 CUDA inference
  • Backend selection: CUDA FP16 -> CUDA INT8_FP16/INT8 -> CPU INT8 fallback
  • Sequential GPU arbiter: STT holds strict GPU priority over Local LLM
  • Single-model lifecycle (explicit unload + GC before model/backend switches)
       │
       ▼
 [Transcription & Language Layer] (whisp/transcriber.py, whisp/cleanup.py)
  • faster-whisper inference with multilingual & Tamil-English code-switching primers
  • Combining-mark-safe regex cleanup, snippets, styles, and insertion planning
       │
       ├──▶ [Voice Control & Local Ollama] (whisp/commands.py, whisp/locallm.py)
       │      • Word-boundary pattern matcher + safe phrase normalization
       │      • Loopback-only Ollama (127.0.0.1:11434) / GGUF / ONNX text intelligence
       │
       └──▶ [Foreground-Safe Delivery] (whisp/app.py, whisp/inject.py, whisp/appcontext.py)
              • Foreground HWND & password-field re-verification before insertion
              • Hotkey-release gating + GetClipboardSequenceNumber() clipboard restore
```

---

## 2. All 16 Execution Paths

1. **Startup & Shutdown (`whisp/app.py`, `whisp/logsetup.py`):** Single-instance TCP socket bind on `127.0.0.1:48917`; rotating `whisp.log` (1 MB × 3 backups); dedicated hook controller thread, model preloader, mic scanner, browser bridge, system tray, and main-thread tkinter overlay. Orderly `App.quit()` cancels active timers, unhooks keyboard hooks, drains active workers, stops the bridge server, unloads models, flushes logs, and tears down the UI cleanly.
2. **Microphone Initialization (`whisp/audio.py`):** `scan_mics()` excludes virtual Windows mappers (`Microsoft Sound Mapper`, `Primary Sound Capture Driver`) and truncated MME duplicates, deduplicating physical hardware across HostAPIs (`WASAPI > DirectSound > MME`) and selecting the active microphone.
3. **Audio Recording (`whisp/audio.py`):** PortAudio input callback pushes float32 frames under `_lock` into `_frames` and `levels` (`maxlen=40`); `stop()` halts and closes the stream before draining `_frames` so no tail samples are dropped, then resamples to 16 kHz.
4. **Hotkey Detection (`whisp/app.py`, `whisp/chords.py`):** Hook callbacks remain non-blocking (updating state and posting transitions onto `_ctrl_queue`). `ChordMatcher` reconciles physical modifier state via Win32 `GetAsyncKeyState` if a key-up event is lost across focus or UAC boundaries.
5. **Audio Preprocessing (`whisp/audio.py`, `whisp/vad.py`):** `resample()` uses a 3:1 integer decimation fast path (`48 kHz -> 16 kHz`) and Blackman-windowed sinc FIR interpolation for arbitrary rates; `vad.py` removes DC offset and runs Silero VAD v6 (`CPUExecutionProvider`) with RMS fallback.
6. **Model Initialization (`whisp/transcriber.py`, `whisp/hardware.py`):** Probes CUDA device availability and cuBLAS 12 DLL readiness, runs a lightweight smoke inference verification, initializes `WhisperModel` on `cuda` (`float16` or `int8_float16`) or `cpu` (`int8`, capped to physical cores), and falls back automatically if GPU init or execution fails.
7. **Transcription Execution (`whisp/transcriber.py`):** Uses pre-trimmed VAD segments when upstream VAD already ran, passes user-prioritized hotwords and script/code-switching primers into `initial_prompt`, collapses repeated Whisper phrase loops, and tracks per-take latency and real-time factor (RTF).
8. **Text Cleanup & Formatting (`whisp/cleanup.py`, `whisp/styles.py`, `whisp/snippets.py`, `whisp/planner.py`):** Filler removal -> dictionary replacements -> punctuation normalization (preserving `.py`/domains and Indic combining marks) -> snippet expansion -> app-aware style preset -> optional LLM polish -> cursor-context insertion planning.
9. **Text Insertion (`whisp/inject.py`, `whisp/appcontext.py`):** Re-verifies the foreground window and password-field state at delivery time, waits for active hotkey keys to release, and inserts via sequence-guarded clipboard `Ctrl+V` or Unicode `SendInput`.
10. **Clipboard Management (`whisp/inject.py`, `whisp/editing.py`):** Saves/restores only text clipboard contents while comparing `GetClipboardSequenceNumber()` so external copies and non-text clipboard items are never clobbered; guarantees `SENTINEL` cleanup in `capture_selection()`.
11. **Voice Command Processing (`whisp/commands.py`, `whisp/volume.py`):** Compound splitting -> learned phrases -> strict regex matching -> guarded command repair -> screenshot directory safety (`~/Pictures` / `~/OneDrive/Pictures`) -> Core Audio volume / WMI brightness / Start Menu launch / SAPI feedback.
12. **Local LLM Processing (`whisp/locallm.py`, `whisp/editing.py`):** Supports loopback-only Ollama (`127.0.0.1` / `localhost` / `::1`) plus optional `llama.cpp` and ONNX Runtime under `ResourceManager` GPU arbitration with explicit timeouts and 6 writing modes (grammar, rewrite, summarize, professional, technical, code cleanup).
13. **Background Threads & Workers (`whisp/app.py`, `whisp/bridge.py`, `whisp/streaming.py`):** Persistent recorder controller worker, locked `StreamingTranscriber`, tracked `threading.Timer` take limits cancelled on stop/abort/quit, asyncio WebSocket bridge (`127.0.0.1:48918`), and daemon tray thread.
14. **Settings Persistence (`whisp/configio.py`, `whisp/configcheck.py`, `whisp/settings.py`):** Validates/clamps configuration keys against `config.default.json`, saves atomically via `.tmp` + `os.replace()` under lock, and applies heavy reloads off the tkinter UI thread.
15. **History & Recovery (`whisp/history.py`, `whisp/recovery.py`):** Atomic `history.jsonl` storage (1 MB cap, BM25 search, stats/RTF telemetry) + DPAPI-encrypted `recovery/last_take.bin` (24h TTL) + in-memory `Ledger`.
16. **Windows Packaging (`packaging/whisplocal.spec`, `packaging/launcher.py`, `packaging/build.bat`):** PyInstaller one-folder windowed build (`WhispLocal.exe`) bundling CTranslate2 DLLs and Silero VAD assets with `--self-test` verification.
