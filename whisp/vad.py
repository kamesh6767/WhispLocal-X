"""Voice Activity Detection (Silero VAD v6 via faster-whisper/onnxruntime).

Evaluates recorded audio before Whisper inference so silent/DC-biased/non-speech
clips (fan hum, keyboard clatter, muted mic bias) do not trigger Whisper
hallucinations, and trims leading/trailing silence without clipping word onsets.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from audio import SAMPLE_RATE, SILENCE_RMS, ac_rms, rms
from logsetup import get_logger

_log = get_logger("vad")

DEFAULT_VAD_THRESHOLD = 0.45
DEFAULT_MIN_SILENCE_MS = 400
DEFAULT_SPEECH_PAD_MS = 250
_BRIDGE_SILENCE_MS = 80


@dataclass
class VadResult:
    has_speech: bool
    audio: np.ndarray
    chunks: list[dict]
    vad_used: bool
    vad_trimmed: bool
    rms_level: float
    ac_rms_level: float
    speech_seconds: float
    reason: str


def detect_speech(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    threshold: float = DEFAULT_VAD_THRESHOLD,
    min_silence_ms: int = DEFAULT_MIN_SILENCE_MS,
    speech_pad_ms: int = DEFAULT_SPEECH_PAD_MS,
    enabled: bool = True,
) -> VadResult:
    """Inspect 16 kHz mono float32 audio and extract speech segments.

    Falls back gracefully to DC-removed AC energy checking if onnxruntime or
    faster_whisper.vad is unavailable.
    """
    if audio is None or len(audio) == 0:
        empty = np.array([], dtype=np.float32)
        return VadResult(False, empty, [], False, False, 0.0, 0.0, 0.0, "empty")

    x = np.asarray(audio, dtype=np.float32)
    r = rms(x)
    ac = ac_rms(x)

    if r < SILENCE_RMS or ac < SILENCE_RMS * 0.2:
        return VadResult(False, x, [], False, False, r, ac, 0.0, "silent_or_dc")

    # Remove constant DC offset only if measurable bias exists (preserves raw
    # speech amplitude without introducing any spectral distortion).
    dc = float(np.mean(x))
    if abs(dc) > 1e-4:
        x = (x - np.float32(dc)).astype(np.float32)

    if not enabled:
        return VadResult(True, x, [], False, False, r, ac, len(x) / sample_rate, "vad_disabled")

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except Exception as e:
        _log.debug("Silero VAD unavailable (%s); using AC-RMS gate", e)
        return VadResult(True, x, [], False, False, r, ac, len(x) / sample_rate, "energy_fallback")

    try:
        opts = VadOptions(
            threshold=threshold,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        chunks = get_speech_timestamps(x, opts, sampling_rate=sample_rate)
    except Exception as e:
        _log.warning("Silero VAD execution failed (%s); keeping raw audio", e)
        return VadResult(
            True, x, [], False, False, r, ac, len(x) / sample_rate, "vad_error_fallback"
        )

    if not chunks:
        return VadResult(False, x, [], True, False, r, ac, 0.0, "no_speech_vad")

    # Concatenate padded speech chunks with a brief 80 ms silence bridge between
    # separated phrases so decoder word boundaries stay natural.
    bridge = np.zeros(int(sample_rate * _BRIDGE_SILENCE_MS / 1000), dtype=np.float32)
    pieces = []
    speech_samples = 0
    for idx, ch in enumerate(chunks):
        start = max(0, int(ch["start"]))
        end = min(len(x), int(ch["end"]))
        if end <= start:
            continue
        if idx > 0 and len(bridge) > 0:
            pieces.append(bridge)
        pieces.append(x[start:end])
        speech_samples += end - start

    if not pieces:
        return VadResult(False, x, [], True, False, r, ac, 0.0, "no_speech_vad")

    trimmed = np.concatenate(pieces).astype(np.float32, copy=False)
    return VadResult(
        True,
        trimmed,
        chunks,
        True,
        True,
        r,
        ac,
        speech_samples / float(sample_rate),
        "speech_detected",
    )
