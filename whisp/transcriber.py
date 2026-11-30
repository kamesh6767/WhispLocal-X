"""Local speech-to-text via faster-whisper (CTranslate2, GPU CUDA FP16/INT8 with
automatic CPU INT8 fallback).

The model loads lazily on first use (or preloads at startup) and stays
resident so later transcriptions skip the load cost.
"""
import gc
import os
import re
import threading

import hardware
from logsetup import get_logger

_log = get_logger("model")

# Built-in faster-whisper model names. Anything else is treated as a local
# model directory or a Hugging Face repo id (e.g. "Systran/faster-whisper-small").
KNOWN_MODELS = (
    "tiny", "tiny.en", "base", "base.en", "small", "small.en",
    "distil-small.en", "medium", "medium.en", "distil-medium.en",
    "large-v1", "large-v2", "large-v3", "large", "distil-large-v2",
    "distil-large-v3", "distil-large-v3.5", "large-v3-turbo", "turbo",
)


class ModelLoadError(RuntimeError):
    """The speech model could not be loaded. ``str(err)`` is a short,
    user-facing explanation; ``err.hint`` says what to do about it and
    ``err.__cause__`` holds the original exception for the log."""

    def __init__(self, message, hint=""):
        super().__init__(message)
        self.hint = hint

    def user_message(self):
        return f"{self}. {self.hint}" if self.hint else str(self)


def explain_load_error(model_name, exc):
    """Map a raw load failure to a ModelLoadError with an actionable hint.

    faster-whisper / huggingface_hub / CTranslate2 raise a zoo of
    exception types; we classify on type name and message text so this
    works without importing any of them."""
    kind = type(exc).__name__
    text = f"{kind}: {exc}".lower()
    if isinstance(exc, MemoryError) or "out of memory" in text or \
            "bad_alloc" in text or "cannot allocate" in text:
        return ModelLoadError(
            f"Not enough memory to load the '{model_name}' model",
            "Pick a smaller model (tiny or base) in Settings.")
    if "no space left" in text or "errno 28" in text or "disk full" in text:
        return ModelLoadError(
            f"Not enough disk space to download the '{model_name}' model",
            "Free some space on the drive that holds your user folder.")
    if "invalid model size" in text or "repositorynotfound" in text or \
            "repository not found" in text or "401 client error" in text:
        return ModelLoadError(
            f"Unknown speech model '{model_name}'",
            "Choose a model from the list in Settings.")
    if any(w in text for w in ("connection", "timed out", "timeout",
                               "offline", "localentrynotfound",
                               "name resolution", "getaddrinfo",
                               "max retries", "ssl", "proxy")):
        return ModelLoadError(
            f"The '{model_name}' model is not downloaded yet and the download "
            "failed",
            "Connect to the internet once (or run setup.bat) so the model "
            "can be downloaded; after that WhispLocal works offline.")
    if isinstance(exc, ImportError) or (isinstance(exc, OSError) and (
            "dll" in text or "ctranslate2" in text)):
        return ModelLoadError(
            "The speech engine is not installed correctly",
            "Re-run setup.bat to reinstall the dependencies.")
    if "unable to open file" in text or "model.bin" in text or \
            "corrupt" in text or "invalid argument" in text:
        return ModelLoadError(
            f"The downloaded '{model_name}' model looks damaged",
            "Delete it from %USERPROFILE%\\.cache\\huggingface\\hub and "
            "restart WhispLocal to download it again.")
    return ModelLoadError(f"Could not load the '{model_name}' model ({kind})",
                          "See whisp.log for details.")

# Proper nouns Whisper commonly mangles (e.g. "Claude" -> "cloud"). These
# are always offered as recognition hints so names come out right.
DEFAULT_HOTWORDS = (
    "Claude Anthropic ChatGPT OpenAI GitHub GitLab WhispLocal Obsidian "
    "Spotify YouTube OBS Studio Discord Notion Docker Kubernetes Python "
    "JavaScript TypeScript Chrome Edge Firefox VS Code npm API JSON "
    "CTranslate2 faster-whisper Silero CUDA Ollama PyTorch RTX localhost"
)

_PHANTOM_FILLERS = frozenset({
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe",
    "subtitles by",
    "amara.org",
    "mbc",
})

# For languages where Whisper sometimes falls back to the Latin alphabet,
# a short prompt in the native script steers the output to that script.
SCRIPT_PRIMERS = {
    "hi": "नमस्ते, यह हिंदी में देवनागरी लिपि का एक वाक्य है।",
    "bn": "নমস্কার, এটি বাংলা লিপিতে লেখা একটি বাক্য।",
    "ta": "வணக்கம், நாளைக்கு meeting எத்தனை மணிக்கு? Please GitHub check பண்ணுங்க.",
    "te": "నమస్తే, ఇది తెలుగు లిపిలో రాసిన వాక్యం.",
    "mr": "नमस्कार, हे मराठीत देवनागरी लिपीतील वाक्य आहे.",
    "gu": "નમસ્તે, આ ગુજરાતી લિપિમાં લખેલું વાક્ય છે.",
    "ur": "السلام علیکم، یہ اردو رسم الخط میں لکھا گیا جملہ ہے۔",
    "pa": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਇਹ ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਲਿਖਿਆ ਵਾਕ ਹੈ।",
}

# "Roman script" output (indic_script = "roman"): a Latin-alphabet primer
# steers Whisper toward the way people actually type these languages in
# chat ("kal meeting kitne baje hai?"), English words included. Best
# effort: the model can still switch scripts on some clips.
ROMAN_PRIMERS = {
    "hi": "Haan bhai, kal ki meeting kitne baje hai? Main thoda late "
          "aaunga, please wait karna.",
    "mr": "Ho, udya meeting kiti vajta aahe? Mi thoda late yein.",
    "bn": "Haan, kalke meeting koyta baje? Ami ektu deri te asbo.",
    "ta": "Aamaa, naalai meeting evvalavu manikku? Naan konjam late-aa "
          "varuven, please GitHub check pannunga.",
    "te": "Avunu, repu meeting enni gantalaki? Nenu konchem late ga "
          "vastanu.",
    "gu": "Haa, kale meeting ketla vage che? Hu thodo late aavish.",
    "pa": "Haan ji, kal meeting kinne vaje hai? Main thoda late aavanga.",
    "ur": "Haan, kal meeting kitne baje hai? Main thora late aaunga.",
}


def compose_hotwords(user_hotwords=None, max_terms=64):
    """Put caller/user vocabulary first, deduplicate case-insensitively with
    DEFAULT_HOTWORDS, and cap total terms to keep Whisper's hint window focused."""
    seen = set()
    ordered = []
    for raw_block in (user_hotwords or "", DEFAULT_HOTWORDS):
        for tok in raw_block.split():
            key = tok.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(tok)
            if len(ordered) >= max_terms:
                return " ".join(ordered)
    return " ".join(ordered)


_SCRIPT_RANGES = {
    "ta": (("\u0B80", "\u0BFF"),),
    "hi": (("\u0900", "\u097F"),),
    "mr": (("\u0900", "\u097F"),),
    "ne": (("\u0900", "\u097F"),),
    "sa": (("\u0900", "\u097F"),),
    "bn": (("\u0980", "\u09FF"),),
    "te": (("\u0C00", "\u0C7F"),),
    "kn": (("\u0C80", "\u0CFF"),),
    "ml": (("\u0D00", "\u0D7F"),),
    "gu": (("\u0A80", "\u0AFF"),),
    "pa": (("\u0A00", "\u0A7F"),),
    "ur": (("\u0600", "\u06FF"),),
    "ar": (("\u0600", "\u06FF"),),
    "fa": (("\u0600", "\u06FF"),),
    "ru": (("\u0400", "\u04FF"),),
    "uk": (("\u0400", "\u04FF"),),
    "ja": (("\u3040", "\u30FF"), ("\u4E00", "\u9FFF")),
    "zh": (("\u4E00", "\u9FFF"),),
    "ko": (("\uAC00", "\uD7AF"),),
}


def has_expected_script(text, lang):
    """True if ``lang`` has a non-Latin script and ``text`` contains at least
    one character from that Unicode block (guards mixed/Indic output against
    forced English language retries)."""
    ranges = _SCRIPT_RANGES.get(lang or "")
    if not ranges or not text:
        return False
    return any(lo <= ch <= hi for ch in text for lo, hi in ranges)


_REPEAT_LOOP_RE = re.compile(
    r"\b([A-Za-z0-9']+(?:\s+[A-Za-z0-9']+){0,3})(?:\s+\1){2,}\b",
    re.I,
)


def _collapse_phrase_loops(text):
    """Collapse runaway Whisper 3+ identical phrase loops inside one segment."""
    return _REPEAT_LOOP_RE.sub(r"\1", text)


def _join_segments(segments):
    """Collect Whisper segments while suppressing phantom non-speech hallucinations
    and duplicate adjacent beam loops."""
    out = []
    prev_norm = ""
    raw_list = list(segments)
    for seg in raw_list:
        txt = _collapse_phrase_loops((getattr(seg, "text", "") or "").strip())
        if not txt:
            continue
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        if no_speech > 0.85 and avg_lp < -1.15:
            continue
        norm = txt.lower().strip(" .!?,;:")
        if len(raw_list) == 1 and norm in _PHANTOM_FILLERS and no_speech > 0.55:
            continue
        if norm and norm == prev_norm:
            continue
        prev_norm = norm
        if out and txt[0] in ",.!?;:":
            out[-1] = out[-1] + txt
        else:
            out.append(txt)
    return " ".join(out).strip()


class _CudaFallbackNeeded(RuntimeError):
    """Internal signal that CUDA init/verification failed and CPU fallback should run."""


class Transcriber:
    """Lazily-loaded faster-whisper wrapper with GPU-first backend selection
    and automatic CPU INT8 fallback.

    Holds decode settings (model, language, beam size, backend, CPU threads)
    from ``config`` and loads the model on first use behind a lock so
    concurrent callers share a single instance.
    """

    def __init__(self, config, hardware_profile=None, resources=None, on_status=None):
        self.model_name = config.get("model") or "base"
        self.language = config.get("language") or None  # None = auto-detect
        self.beam_size = _as_int(config.get("beam_size"), 2, lo=1)
        self.requested_backend = (config.get("inference_backend") or "auto").strip().lower()
        self.requested_compute = (config.get("compute_type") or "auto").strip().lower()
        self.max_vram_mb = _as_int(config.get("max_vram_mb"), 0, lo=0)
        self.max_ram_mb = _as_int(config.get("max_ram_mb"), 0, lo=0)
        self.hardware = hardware_profile or hardware.probe_hardware()
        self.cpu_threads = hardware.recommended_cpu_threads(
            self.hardware, _as_int(config.get("cpu_threads"), 0, lo=0))
        self.script = config.get("indic_script", "native")  # or "roman"
        self.resources = resources
        self.on_status = on_status
        self._model = None
        self._lock = threading.Lock()
        # Active runtime telemetry + fallback reason (for logging and UI).
        self.active_device = None
        self.active_compute_type = None
        self.backend_reason = ""
        self.fallback_reason = None
        # Last load failure (a ModelLoadError), for the UI to report.
        self.last_error = None
        if self.resources is not None:
            self.resources.register_stt(self)

    @property
    def loaded(self):
        return self._model is not None

    def unload(self):
        """Release the loaded CTranslate2 model and trigger garbage collection."""
        with self._lock:
            model = self._model
            self._model = None
            self.active_device = None
            self.active_compute_type = None
        if model is not None:
            inner = getattr(model, "model", None)
            unload_fn = getattr(inner, "unload_model", None) if inner is not None else None
            if callable(unload_fn):
                try:
                    unload_fn(to_cpu=False)
                except Exception:
                    pass
            del model
            gc.collect()

    def load(self):
        """Load the model once and return it.

        Offline first: the model is opened from the local cache without
        touching the network (WhispLocal promises to make no network
        requests of its own). Only when it is not cached yet is it
        downloaded. Any failure is raised as a ModelLoadError with a
        user-facing explanation; the next call retries from scratch.
        """
        with self._lock:
            if self._model is None:
                self._model = self._load_model()
        return self._model

    @staticmethod
    def _is_cuda_runtime_error(exc):
        msg = f"{type(exc).__name__}: {exc}".lower()
        return any(tok in msg for tok in (
            "cuda", "cublas", "cudnn", "curand", "cufft",
            "unsupported compute type", "out of memory", "allocate",
            "no kernel image", "driver", "nvrtc",
        ))

    def _construct_model(self, WhisperModel, device, compute_type):
        kwargs = {
            "device": device,
            "compute_type": compute_type,
            "cpu_threads": self.cpu_threads,
        }
        try:
            model = WhisperModel(self.model_name, local_files_only=True, **kwargs)
            _log.info("model '%s' loaded from local cache (%s/%s)",
                      self.model_name, device, compute_type)
            return model
        except Exception as cached_err:
            if device == "cuda" and self._is_cuda_runtime_error(cached_err):
                raise _CudaFallbackNeeded(str(cached_err)) from cached_err
            if os.path.isdir(self.model_name) or isinstance(cached_err, MemoryError):
                raise cached_err
            _log.info("model '%s' not in the local cache (%s); downloading",
                      self.model_name, type(cached_err).__name__)
            if callable(self.on_status):
                try:
                    self.on_status("downloading", self.model_name)
                except Exception:
                    pass
            try:
                model = WhisperModel(self.model_name, **kwargs)
            except Exception as dl_err:
                if device == "cuda" and self._is_cuda_runtime_error(dl_err):
                    raise _CudaFallbackNeeded(str(dl_err)) from dl_err
                raise
            _log.info("model '%s' downloaded and loaded (%s/%s)",
                      self.model_name, device, compute_type)
            return model

    def _verify_cuda_model(self, model):
        """Verify that CTranslate2 CUDA inference actually executes (cuBLAS/
        kernel compatibility), since WhisperModel.__init__ can succeed even when
        cublas64_12.dll is missing."""
        inner = getattr(model, "model", None)
        if inner is None or not hasattr(inner, "encode"):
            return  # mocked test model
        import numpy as np
        silent = np.zeros(3200, dtype=np.float32)
        segs, _info = model.transcribe(
            silent, beam_size=1, vad_filter=False, condition_on_previous_text=False)
        for _ in segs:
            break

    def _load_model(self):
        try:
            from faster_whisper import WhisperModel
        except Exception as e:  # ImportError, or a DLL load failure
            raise self._failed(e) from e

        device, compute_type, reason = hardware.select_backend(
            self.hardware,
            requested_backend=self.requested_backend,
            requested_compute=self.requested_compute,
            model_name=self.model_name,
            max_vram_mb=self.max_vram_mb,
        )
        self.backend_reason = reason
        self.fallback_reason = None

        need_vram = (
            hardware.estimate_model_vram_mb(self.model_name, compute_type)
            if device == "cuda"
            else 0
        )
        need_ram = hardware.estimate_model_ram_mb(self.model_name)
        if self.resources is not None:
            self.resources.reclaim_for_stt(need_vram_mb=need_vram, need_ram_mb=need_ram)
            ok_ram, _, ram_msg = self.resources.check_ram_headroom(self.model_name, device)
            if not ok_ram:
                _log.warning("RAM limit warning: %s", ram_msg)

        attempts = [(device, compute_type)]
        if device == "cuda":
            if self.requested_compute == "auto" and compute_type == "float16" \
                    and "int8_float16" in self.hardware.cuda_compute_types:
                attempts.append(("cuda", "int8_float16"))
            cpu_ct = "int8" if "int8" in self.hardware.cpu_compute_types else "float32"
            attempts.append(("cpu", cpu_ct))

        last_exc = None
        for idx, (dev, ctype) in enumerate(attempts):
            model = None
            try:
                model = self._construct_model(WhisperModel, dev, ctype)
                if dev == "cuda":
                    self._verify_cuda_model(model)
                self.active_device = dev
                self.active_compute_type = ctype
                self.last_error = None
                _log.info("speech engine active: device=%s compute=%s (%s)",
                          dev, ctype, reason if idx == 0 else self.fallback_reason)
                return model
            except Exception as e:
                last_exc = e
                if model is not None:
                    del model
                    gc.collect()
                if dev == "cuda" and idx + 1 < len(attempts):
                    self.fallback_reason = f"CUDA {ctype} failed ({e})"
                    _log.warning("CUDA %s unusable (%s); trying fallback", ctype, e)
                    continue
                raise self._failed(e) from e
        raise self._failed(last_exc or RuntimeError("model load failed"))

    def _failed(self, exc):
        """Record and log a load failure; return the ModelLoadError."""
        err = explain_load_error(self.model_name, exc)
        self.last_error = err
        _log.error("model '%s' failed to load: %s", self.model_name,
                   err.user_message(), exc_info=exc)
        return err

    def _run_transcribe(
        self, model, audio, task, lang, initial_prompt, hotwords_kw,
        pre_trimmed=False,
    ):
        kwargs = {
            "task": task,
            "language": lang,
            "beam_size": self.beam_size,
            "initial_prompt": initial_prompt,
            "hotwords": hotwords_kw,
            "vad_filter": not pre_trimmed,
            "vad_parameters": None if pre_trimmed else {"min_silence_duration_ms": 400},
            "condition_on_previous_text": False,
        }
        if pre_trimmed:
            kwargs["no_speech_threshold"] = 0.72
        segments, info = model.transcribe(audio, **kwargs)
        text = _join_segments(segments)
        return text, info.language, info.language_probability

    def transcribe(
        self,
        audio,
        task="transcribe",
        hotwords=None,
        language=None,
        pre_trimmed=False,
    ):
        """audio: float32 numpy array at 16 kHz.

        language overrides the configured language for this call.
        task="translate" outputs English regardless of spoken language.
        pre_trimmed=True skips running Silero VAD a second time inside
        faster-whisper when upstream VAD already trimmed the clip.
        Returns (text, detected_language, language_probability).
        """
        if audio is None or len(audio) == 0:
            return "", None, 0.0
        model = self.load()
        if task == "translate":
            lang = None  # translation needs auto-detection to work broadly
        else:
            lang = language if language is not None else self.language

        primers = ROMAN_PRIMERS if self.script == "roman" else SCRIPT_PRIMERS
        primer = primers.get(lang) if task == "transcribe" else None
        # User/adaptive hints come first so caller proper nouns fit inside the
        # front of Whisper's attention window ahead of DEFAULT_HOTWORDS.
        effective_hotwords = compose_hotwords(hotwords)
        if primer:
            # faster-whisper drops the hotwords parameter when a prompt is
            # set, so fold the hints into the prompt text itself. Names
            # still transcribe correctly even in script-primer languages.
            prompt = primer + "\n" + effective_hotwords
            initial_prompt, hotwords_kw = prompt, None
        else:
            initial_prompt, hotwords_kw = None, effective_hotwords or None

        try:
            if self.resources is not None:
                need_vram = hardware.estimate_model_vram_mb(
                    self.model_name, self.active_compute_type or "float16"
                ) if self.active_device == "cuda" else 0
                with self.resources.speech_turn(need_vram_mb=need_vram):
                    return self._run_transcribe(
                        model, audio, task, lang, initial_prompt, hotwords_kw,
                        pre_trimmed=pre_trimmed)
            return self._run_transcribe(
                model, audio, task, lang, initial_prompt, hotwords_kw,
                pre_trimmed=pre_trimmed)
        except Exception as e:
            if self.active_device == "cuda" and self._is_cuda_runtime_error(e):
                _log.warning(
                    "CUDA runtime error during transcription (%s); falling back to CPU int8",
                    e,
                )
                self.fallback_reason = f"CUDA runtime error ({e}); fell back to CPU int8"
                self.unload()
                from faster_whisper import WhisperModel
                cpu_ct = "int8" if "int8" in self.hardware.cpu_compute_types else "float32"
                with self._lock:
                    self._model = self._construct_model(WhisperModel, "cpu", cpu_ct)
                    self.active_device = "cpu"
                    self.active_compute_type = cpu_ct
                    model = self._model
                return self._run_transcribe(
                    model, audio, task, lang, initial_prompt, hotwords_kw,
                    pre_trimmed=pre_trimmed)
            raise


def _as_int(value, default, lo=None):
    """int(value), or ``default`` for None/garbage (config is validated on
    load, but a Transcriber can also be built from a hand-made dict)."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, n) if lo is not None else n
