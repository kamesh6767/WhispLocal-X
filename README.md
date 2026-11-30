<p align="center">
  <img src="docs/banner.png" alt="WhispLocal X" width="820">
</p>

<p align="center">
  <a href="https://github.com/kamesh6767/WhispLocal-X/actions/workflows/ci.yml"><img src="https://github.com/kamesh6767/WhispLocal-X/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license">
  <img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/platform-Windows%2011-lightgrey" alt="Windows 11">
  <img src="https://img.shields.io/badge/CUDA-FP16%20%7C%20CPU%20INT8-2ea043" alt="CUDA FP16">
  <img src="https://img.shields.io/badge/offline-100%25-2ea043" alt="Offline">
</p>

**WhispLocal X** is a local, GPU-first AI voice assistant for Windows created by **Kamesh**. Hold a key and talk: in dictation mode your words are typed directly at the cursor, and in voice control mode it launches apps, plays music, searches, manages windows, and edits selected text. Everything — microphone audio, Silero VAD, CUDA Whisper inference, history, and optional Ollama text intelligence — stays strictly on your machine.

<p align="center">
  <img src="docs/waveform.gif" alt="Recording indicator with a live waveform" width="360">
</p>

## Modes

<p align="center">
  <img src="docs/modes.svg" alt="Dictation, voice control, and translate modes" width="860">
</p>

Switch modes from the system tray, or give dictation, translate, voice control, and voice editing each their own hotkey.

## What it does

- **GPU-first Whisper inference:** Automatically detects NVIDIA GPUs, verifies CUDA 12 cuBLAS runtime readiness and CTranslate2 compatibility, and runs on **CUDA FP16** (`int8_float16` when VRAM is tight) with seamless automatic fallback to **CPU INT8**.
- **Silero VAD pre-filtering:** Filters silence, DC offset, and fan/background hum before Whisper inference to cut latency and eliminate phantom hallucinations.
- **Resource & VRAM arbitration:** Tracks live GPU VRAM, system RAM, and process RSS, prevents duplicate model instances, supports configurable VRAM/RAM limits and idle unloading, and gives speech recognition priority over local LLM jobs.
- **Optional local Ollama text intelligence:** Connects strictly to loopback Ollama (`127.0.0.1:11434`, plus optional GGUF/ONNX) for grammar correction, rewriting, summarization, professional writing, technical writing, and code dictation cleanup.
- **App-aware writing styles & snippets:** Automatically formats prose formally for email/docs, casually for chat, verbatim for code/terminals, expands spoken shortcuts (`my email => kamesh@example.com`), and learns corrections locally in `adaptive.json`.
- **Voice control & safety guardrails:** Launches Start Menu & Store apps, controls volume/brightness/media/windows, saves screenshots, writes Obsidian notes, and never runs arbitrary shell commands or cloud uploads (`GUARDRAILS.md`).
- **Live telemetry & recovery:** Tray and **Settings → Engine & Status** display active backend (`CUDA FLOAT16` / `CPU INT8`), GPU VRAM usage, microphone status, live previews, and per-take latency/RTF stats, with DPAPI-encrypted last-take recovery and Incognito mode.

## Pipeline & Architecture

```text
hotkey -> 16 kHz audio + Silero VAD -> faster-whisper (CUDA FP16 -> CPU INT8 fallback)
       -> cleanup & styles (+ optional loopback Ollama) -> safe target-window insert
```

<p align="center">
  <img src="docs/architecture.svg" alt="WhispLocal X GPU-first pipeline" width="860">
</p>

### Measured Performance (RTX 4060 Laptop GPU vs Ryzen 7 CPU)

<p align="center">
  <img src="docs/benchmark.svg" alt="Benchmark comparing CUDA float16, CUDA int8_float16, and CPU int8" width="860">
</p>

Measured on Windows 11 with **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** and **AMD Ryzen 7 7435HS (8 physical cores)** using `base` (`beam_size=2`, Silero VAD trimmed):

| Clip (Raw Duration) | CUDA `float16` | CUDA `int8_float16` | CPU `int8` (8 threads) | Speedup (`float16` vs CPU) |
|---|---:|---:|---:|---:|
| Short command (`1.60 s`) | **62.8 ms** | 73.6 ms | 1115.0 ms | **17.8x faster** |
| Action command (`4.00 s`) | **93.2 ms** | 122.1 ms | 1171.5 ms | **12.6x faster** |
| Proper nouns (`4.91 s`) | **105.7 ms** | 154.2 ms | 1232.9 ms | **11.7x faster** |
| Medium dictation (`8.81 s`) | **136.6 ms** | 203.1 ms | 1311.0 ms | **9.6x faster** |
| Long dictation (`20.43 s`) | **278.1 ms** | 426.6 ms | 1621.8 ms | **5.8x faster** |

Available Whisper models in Settings range from `tiny` and `base` up through `small`, `medium`, `distil-large-v3`, `large-v3-turbo`, and `large-v3`. Selecting a model downloads weights from Hugging Face once on first use; all subsequent runs are completely offline.

### Languages & Tamil Code-Switching

Pick your language from the tray menu or Settings, or leave auto-detect on. For Tamil, Hindi, Bengali, Telugu, Marathi, Gujarati, Punjabi, and Urdu, **WhispLocal X** supports native-script primers tuned for natural mixed speech (preserving embedded English technical terms while protecting Indic combining vowel signs) as well as phonetic Roman script (`indic_script = "roman"`).

## Voice Control & Editing

<p align="center">
  <img src="docs/command-states.png" alt="Voice control indicator states" width="420">
</p>

<p align="center">
  <img src="docs/command-flow.svg" alt="Open command decision flow" width="860">
</p>

- **Quick rules (no LLM needed):** `"make it formal"`, `"turn this into bullet points"`, `"replace Monday with Tuesday"`, `"snake case user id"`, `"open spotify"`, `"take a screenshot"`, `"what's the time"`.
- **Shortcuts & Vocabulary:** Add shortcuts like `my email => kamesh@example.com` or `sign off => Thanks,\nKamesh`, plus custom vocabulary words prioritized ahead of built-in technical hotwords.
- **Voice editing with Ollama (`qwen3.5:4b` etc.):** Select text, hold the edit hotkey, and say *"summarize this"*, *"fix grammar"*, *"rewrite concisely"*, or *"make it technical"*.

## Settings, Engine Status & History

<table>
  <tr>
    <td align="center"><img src="docs/settings.png" alt="Settings window" width="430"></td>
    <td align="center"><img src="docs/history.png" alt="History window" width="430"></td>
  </tr>
  <tr>
    <td align="center">Settings & Engine Status</td>
    <td align="center">History (double-click to copy, Correct to teach)</td>
  </tr>
</table>

<p align="center">
  <img src="docs/comparison.svg" alt="WhispLocal X versus cloud dictation" width="860">
</p>

## Install & Run

### Requirements

- Windows 10 or 11 (64-bit).
- Python 3.11+ (source install).
- Optional: NVIDIA RTX/CUDA GPU with NVIDIA driver + CUDA 12 cuBLAS runtime (discovered automatically from installed toolkits, `nvidia-cublas-cu12`, or local Ollama CUDA libraries); falls back to CPU INT8 when absent.
- Optional: [Ollama](https://ollama.com) running locally on `http://127.0.0.1:11434` (`ollama pull qwen3.5:4b`) for local LLM editing.

### From source

```cmd
git clone https://github.com/kamesh6767/WhispLocal-X.git
cd WhispLocal-X
setup.bat
install_shortcuts.bat
```

Run anytime from Command Prompt:

```cmd
cd WhispLocal-X
venv\Scripts\python.exe whisp\app.py
```

Or double-click `WhispLocal.vbs` for silent tray launch (`debug.bat` keeps a console window open for troubleshooting).

### Standalone build

```cmd
packaging\build.bat
```

Produces `dist\WhispLocal\WhispLocal.exe` and verifies runtime imports and Silero VAD assets via `WhispLocal.exe --self-test`.

## Privacy

- All audio capture, Silero VAD filtering, speech-to-text, cleanup, and optional Ollama calls stay strictly on loopback/local disk. Remote non-loopback LLM URLs are explicitly rejected.
- `config.json`, `history.jsonl`, `adaptive.json`, and encrypted last-take recovery live locally beside the application. See [GUARDRAILS.md](GUARDRAILS.md) and [SECURITY.md](SECURITY.md) for security boundaries.

## Development & Tests

```cmd
venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m compileall -q whisp packaging tests warmup.py mic_test.py
```

Detailed engineering audits and benchmarks live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BUG_AUDIT.md](docs/BUG_AUDIT.md), [docs/HARDWARE_AUDIT.md](docs/HARDWARE_AUDIT.md), and [docs/BASELINE_BENCHMARK.md](docs/BASELINE_BENCHMARK.md).

## License

[MIT](LICENSE) © Kamesh
