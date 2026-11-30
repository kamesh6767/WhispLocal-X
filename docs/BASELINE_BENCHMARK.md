# WhispLocal X — CPU vs CUDA Benchmark Report

**Hardware:** Windows 11 (`10.0.26300`), AMD Ryzen 7 7435HS (8C / 16T), 15.82 GiB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM, Driver 596.36, CUDA Cap 8.9).
**Model:** `Systran/faster-whisper-base` (`beam_size=2`, `vad_filter=True`, `min_silence_duration_ms=400`), `ctranslate2==4.9.1`, `faster-whisper==1.2.1`.
**Test Audio:** Identical 16 kHz mono float32 WAV clips synthesized via Windows SAPI (`SAFT16kHz16BitMono`) across 5 speech durations (1.60 s to 20.43 s).

---

## 1. CPU vs CUDA Inference Latency (Model: `base`, `beam_size=2`)

### Model Load & Memory Footprint

| Backend | Compute Type | Threads | Load Time | Process RSS After Load | Peak RSS | VRAM Delta (`nvidia-smi`) |
|---|---|---|---|---|---|---|
| CPU Fallback | `int8` | 8 (physical cores) | 0.929 s | 163.5 MiB | 333.5 MiB | 0 MiB |
| CUDA (cuBLAS 12 verified) | `float16` | — | **0.426 s** | 389.7 MiB | — | +243 MiB |
| CUDA (cuBLAS 12 verified) | `int8_float16` | — | 0.474 s | 695.2 MiB | — | **+97 MiB** |
| CUDA (cuBLAS 12 verified) | `int8` | — | 0.488 s | 712.4 MiB | — | +96 MiB |

### Transcription Latency & Real-Time Factor (Warm Pass, End-to-End Pipeline)

| Clip | Audio Dur | CPU `int8` (8T) | CUDA `float16` | CUDA `int8_float16` | Speedup (`float16` vs CPU) |
|---|---|---|---|---|---|
| `short_utterance` ("Volume up.") | 1.60 s | 1115.0 ms (RTF 0.697) | **62.8 ms** (RTF 0.039) | 73.6 ms (RTF 0.046) | **17.8x faster** |
| `cmd_short` ("Open Chrome and search YouTube...") | 4.00 s | 1171.5 ms (RTF 0.293) | **93.2 ms** (RTF 0.023) | 122.1 ms (RTF 0.031) | **12.6x faster** |
| `proper_nouns` ("I asked Claude on GitHub...") | 4.91 s | 1232.9 ms (RTF 0.251) | **105.7 ms** (RTF 0.022) | 154.2 ms (RTF 0.031) | **11.7x faster** |
| `dictation_med` (8.81 s) | 8.81 s | 1311.0 ms (RTF 0.149) | **136.6 ms** (RTF 0.016) | 203.1 ms (RTF 0.023) | **9.6x faster** |
| `dictation_long` (20.43 s) | 20.43 s | 1621.8 ms (RTF 0.079) | **278.1 ms** (RTF 0.014) | 426.6 ms (RTF 0.021) | **5.8x faster** |

### Cold First-Pass Latency (First Transcription After Load)

| Clip | CPU `int8` | CUDA `float16` | CUDA `int8_float16` | CUDA `int8` |
|---|---|---|---|---|
| `cmd_short` (4.00 s) | 1.206 s | 0.348 s | 0.147 s | 0.133 s |
| `dictation_long` (20.43 s) | 1.640 s | 0.297 s | 0.359 s | 0.511 s |

---

## 2. CPU Thread Count Sweep (`dictation_long`, 20.43 s, CPU `int8`)

| `cpu_threads` | Avg Latency (2 runs) | Runs | Notes |
|---|---|---|---|
| `4` | 1.507 s | 1.503 s, 1.512 s | Half of physical cores |
| **`8`** | **1.464 s** | 1.411 s, 1.516 s | Matches 8 physical cores (optimal default) |
| `16` (`os.cpu_count()`) | 1.760 s | 1.827 s, 1.693 s | ~20% slower due to SMT oversubscription |

---

## 3. Silero VAD v6 (`CPUExecutionProvider`) Overhead

Measured via `faster_whisper.vad.get_speech_timestamps(..., VadOptions(min_silence_duration_ms=400))`:
- **Cold 20.43 s clip (ONNX session load):** 269.6 ms (2 speech chunks)
- **Warm 20.43 s clip:** **33.5 ms** (2 speech chunks)
- **Warm 1.60 s clip:** **3.1 ms** (1 speech chunk)

---

## 4. Automated Test & Bytecode Verification

| Check | Result | Scope |
|---|---|---|
| `pytest` (all 30 test modules, loopback sockets enabled) | **572 passed, 0 failed, 0 skipped** | Unit, regression, audio, VAD, GPU/CPU, Ollama, UI & lifecycle tests |
| `python -m compileall -q whisp packaging tests warmup.py mic_test.py` | **Exit 0** | All application and test modules |
