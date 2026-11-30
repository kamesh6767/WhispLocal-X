"""Microphone capture at 16 kHz mono, the native rate for Whisper models.

Many Windows mics cannot open at 16 kHz directly (they only advertise
44.1/48 kHz). start() tries 16 kHz first and, if the driver refuses,
falls back to the device's native rate, resampling the captured audio to
16 kHz in stop() so the model always receives what it expects.

scan_mics() probes every input device with a short recording and returns
the name of the first one that delivers real audio, so the app can pick
a working microphone instead of trusting a possibly-dead system default.

Opening a device can fail for many reasons on Windows (unplugged since
startup, held in exclusive mode by another app, blocked by the privacy
settings, no input device at all). Recorder.start() retries once after
refreshing PortAudio's device list (hot-plugged headsets), then falls back
from a configured-but-broken device to the system default, and finally
raises MicrophoneError with a message a user can act on.
"""
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd

from logsetup import get_logger

_log = get_logger("audio")

SAMPLE_RATE = 16000
# Below this RMS (float32, roughly -66 dBFS) the mic is effectively
# silent: muted, the wrong device, or Windows privacy blocking access.
SILENCE_RMS = 0.0005

# Outputs/loopbacks and Windows virtual mapper aliases that must never be
# auto-selected as a physical microphone.
NON_MIC_MARKERS = (
    "speaker",
    "output",
    "stereo mix",
    "loopback",
    "microsoft sound mapper",
    "primary sound capture",
)

# Preferred PortAudio HostAPI order on Windows (higher quality / full names first).
_HOSTAPI_RANK = {
    "windows wasapi": 0,
    "windows directsound": 1,
    "mme": 2,
    "windows wdm-ks": 3,
}


class MicrophoneError(RuntimeError):
    """The microphone could not be opened. ``str(err)`` is a short,
    user-facing explanation and ``err.hint`` what to do about it; the
    original exception is chained as ``__cause__``."""

    def __init__(self, message, hint=""):
        super().__init__(message)
        self.hint = hint

    def user_message(self):
        return f"{self}. {self.hint}" if self.hint else str(self)


# PortAudio error codes (portaudio.h, PaErrorCode).
_PA_INVALID_CHANNELS = -9998
_PA_INVALID_SAMPLE_RATE = -9997
_PA_INVALID_DEVICE = -9996
_PA_DEVICE_UNAVAILABLE = -9985
_PA_HOST_ERROR = -9999


def _pa_code(exc):
    """PaErrorCode from a sounddevice.PortAudioError, else None."""
    args = getattr(exc, "args", ())
    if len(args) >= 2 and isinstance(args[1], int):
        return args[1]
    return None


def explain_device_error(exc, device=None):
    """Map a raw open failure to a MicrophoneError with an actionable hint."""
    code = _pa_code(exc)
    text = str(exc).lower()
    which = f"'{device}'" if device else "the default microphone"
    if "no default input" in text or "error querying device -1" in text or \
            "no input device" in text:
        return MicrophoneError(
            "No microphone found",
            "Plug one in, or enable it in Windows Sound settings > Input.")
    if code == _PA_INVALID_DEVICE or "invalid device" in text:
        return MicrophoneError(
            f"Microphone {which} is not available any more",
            "Reconnect it, or pick another one in Settings > Microphone.")
    if code == _PA_DEVICE_UNAVAILABLE or "unavailable" in text or \
            "busy" in text or "in use" in text:
        return MicrophoneError(
            f"Microphone {which} is busy",
            "Close apps using it in exclusive mode, or pick another mic in "
            "Settings > Microphone.")
    if code == _PA_HOST_ERROR or "host error" in text or \
            ("access" in text and "denied" in text):
        return MicrophoneError(
            "Windows blocked microphone access",
            "Settings > Privacy & security > Microphone: turn on 'Let "
            "desktop apps access your microphone'.")
    if code in (_PA_INVALID_SAMPLE_RATE, _PA_INVALID_CHANNELS) or \
            "sample rate" in text or "channels" in text:
        return MicrophoneError(
            f"Microphone {which} does not support mono recording at a usable "
            "sample rate", "Pick another mic in Settings > Microphone.")
    return MicrophoneError(f"Could not open microphone {which}",
                           "Run mic_test.py or see whisp.log for details.")


def refresh_devices():
    """Re-scan audio hardware. PortAudio snapshots the device list when it
    initialises, so a headset plugged in after launch is invisible (and
    indices shift) until it is re-initialised. Only call this while no
    stream is open. Returns True on success."""
    try:
        sd._terminate()
        sd._initialize()
        return True
    except Exception as e:  # private API: never let it break recording
        _log.warning("could not refresh the audio device list: %s", e)
        return False


def is_mic_device(name):
    """True unless the device name marks it as an output or loopback."""
    return not any(m in (name or "").lower() for m in NON_MIC_MARKERS)


def _hostapi_names():
    """Return {hostapi_index: lowercase_name} safely (mocks may omit it)."""
    try:
        apis = sd.query_hostapis()
        if isinstance(apis, (list, tuple)):
            return {
                i: (h.get("name") or "").lower()
                for i, h in enumerate(apis)
                if isinstance(h, dict)
            }
    except Exception:
        pass
    return {}


def _dev_rank(dev, api_names):
    idx = dev.get("hostapi")
    api = api_names.get(idx, "") if idx is not None else ""
    return _HOSTAPI_RANK.get(api, 10)


def _is_mme_truncation(short_name, full_name):
    """MME caps device names at 31 characters on Windows."""
    s = short_name.lower()
    f = full_name.lower()
    return len(s) >= 28 and len(f) > len(s) and f.startswith(s)


def list_physical_input_devices():
    """Return unique user-facing input device names, filtering speakers/
    loopbacks/virtual mappers and collapsing 31-char MME truncations when the
    full device name is present on DirectSound/WASAPI."""
    try:
        devices = sd.query_devices()
    except Exception:
        return []
    api_names = _hostapi_names()
    raw = []
    for dev in devices:
        if dev.get("max_input_channels", 0) <= 0:
            continue
        name = (dev.get("name") or "").strip()
        if not name or not is_mic_device(name):
            continue
        raw.append((_dev_rank(dev, api_names), name))
    # Sort preferred HostAPIs first so full names precede 31-char MME truncations.
    raw.sort(key=lambda item: item[0])
    names = []
    for _rank, name in raw:
        if name in names:
            continue
        if any(_is_mme_truncation(name, existing) for existing in names):
            continue
        names = [n for n in names if not _is_mme_truncation(n, name)]
        names.append(name)
    return names


def scan_mics(seconds=1.5):
    """Probe input devices in order and return the name of the first one
    that delivers real audio (RMS at or above SILENCE_RMS), or None when
    none does.

    Speakers, loopbacks, and OS virtual mappers are skipped; devices that
    fail to open are treated as unusable. Each probe reuses Recorder, so a
    device that only opens at its native sample rate is still measured
    correctly. A result of None means every device was silent or unopenable.
    """
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    api_names = _hostapi_names()
    candidates = []
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) <= 0:
            continue
        name = dev.get("name") or ""
        if not name or not is_mic_device(name):
            continue
        candidates.append((_dev_rank(dev, api_names), idx, name))

    # Deduplicate by name, keeping best HostAPI first and preserving device
    # order within the same HostAPI rank.
    seen_names = []
    ordered = []
    for _rank, _idx, name in sorted(candidates, key=lambda x: (x[0], x[1])):
        if name in seen_names:
            continue
        if any(_is_mme_truncation(name, existing) for existing in seen_names):
            continue
        seen_names.append(name)
        ordered.append(name)

    for name in ordered:
        try:
            level = _probe_device(name, seconds)
        except Exception:
            continue  # cannot open -> not a usable mic right now
        if level >= SILENCE_RMS:
            return name
    return None


def _probe_device(name, seconds):
    """Record `seconds` of audio from a device and return its RMS level,
    or 0.0 when it delivered nothing."""
    # No fallback: a probe must measure *this* device, not the default.
    rec = Recorder(name, fallback_to_default=False)
    rec.start()
    try:
        time.sleep(seconds)
    finally:
        audio = rec.stop()
    return rms(audio) if audio is not None else 0.0


def resolve_input_candidates(name):
    """Return ordered matching sounddevice indices for ``name``:
    exact match -> prefix/MME-truncation match -> substring match, ordered by
    HostAPI preference within each tier."""
    if not name:
        return []
    try:
        devices = sd.query_devices()
    except Exception:
        return []
    api_names = _hostapi_names()
    target = name.strip().lower()
    exact, prefix, substr = [], [], []
    for i, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) <= 0:
            continue
        dname = (dev.get("name") or "").strip().lower()
        if not dname:
            continue
        rank = _dev_rank(dev, api_names)
        if dname == target:
            # Windows MME truncates names at 31 chars (MAXPNAMELEN - 1).
            # If the target itself is 31 chars and a higher-ranked HostAPI
            # (WASAPI/DirectSound) has the full name, group them in the
            # exact bucket so WASAPI/DirectSound still takes priority.
            exact.append((rank, i))
        elif (len(target) == 31 and dname.startswith(target) and rank < 2) or (
            len(dname) == 31 and target.startswith(dname) and rank == 2
        ):
            exact.append((rank, i))
        elif dname.startswith(target) or (len(dname) >= 28 and target.startswith(dname)):
            prefix.append((rank, i))
        elif target in dname:
            substr.append((rank, i))
    ordered = []
    for bucket in (exact, prefix, substr):
        bucket.sort(key=lambda item: (item[0], item[1]))
        for _, idx in bucket:
            if idx not in ordered:
                ordered.append(idx)
    return ordered


def resolve_input_device(name):
    """Map a configured device name to a sounddevice index, or None for
    the system default. A name that matches nothing falls back to the
    default instead of failing every recording."""
    if not name:
        return None
    candidates = resolve_input_candidates(name)
    return candidates[0] if candidates else None


def rms(audio):
    """Root-mean-square level of a float32 array.

    Returns 0.0 for empty input and for non-finite values (NaN/inf can
    appear on broken or loopback devices and must never be treated as a
    real signal, which would bypass the silence check)."""
    if audio is None or not len(audio):
        return 0.0
    arr = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return 0.0
    value = float(np.sqrt(np.mean(arr * arr)))
    return value if np.isfinite(value) else 0.0


def ac_rms(audio):
    """DC-centered RMS level so a constant electrical bias never masks silence."""
    if audio is None or not len(audio):
        return 0.0
    arr = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return 0.0
    centered = arr - np.mean(arr)
    value = float(np.sqrt(np.mean(centered * centered)))
    return value if np.isfinite(value) else 0.0


def _lowpass_fir(cutoff_ratio, num_taps=31):
    """Normalized Blackman-windowed sinc low-pass FIR kernel (unit DC gain)."""
    half = num_taps // 2
    n = np.arange(-half, half + 1, dtype=np.float64)
    h = np.sinc(2.0 * cutoff_ratio * n)
    w = np.blackman(num_taps)
    kernel = h * w
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def resample(audio, src_rate, dst_rate):
    """Resample a mono float32 array between sample rates with anti-aliasing
    when downsampling. Returns the input unchanged when rates already match."""
    if src_rate == dst_rate or len(audio) < 2:
        return audio
    x = np.asarray(audio, dtype=np.float32)
    if dst_rate < src_rate:
        # Anti-alias below the target Nyquist (0.45 * dst_rate / src_rate)
        # before subsampling so high-frequency noise does not alias into speech.
        cutoff = 0.45 * (float(dst_rate) / float(src_rate))
        taps = 31
        kernel = _lowpass_fir(cutoff, num_taps=taps)
        pad = taps // 2
        padded = np.pad(x, (pad, pad), mode="edge")
        filtered = np.convolve(padded, kernel, mode="valid").astype(np.float32)
        if src_rate % dst_rate == 0:
            step = src_rate // dst_rate
            return filtered[::step].astype(np.float32, copy=False)
        x = filtered
    n = max(1, int(round(len(audio) * dst_rate / src_rate)))
    x_old = np.arange(len(x), dtype=np.float64)
    x_new = np.linspace(0.0, float(len(x) - 1), n, dtype=np.float64)
    return np.interp(x_new, x_old, x).astype(np.float32)


class Recorder:
    def __init__(self, device=None, fallback_to_default=True, max_buffer_seconds=3600):
        # Keep the raw configured name for diffing in reload_config;
        # it is re-resolved to a concrete device index at every open, so
        # an unplug/replug (which renumbers devices) cannot point a take
        # at the wrong mic.
        self.device = device
        self.fallback_to_default = fallback_to_default
        self.max_buffer_seconds = max(0, int(max_buffer_seconds or 0))
        self._device_index = resolve_input_device(device)
        # True while the current/last take runs on the system default
        # because the configured device could not be opened.
        self.using_fallback = False
        self.active_device_name = device
        self.overflow_count = 0
        self._frames = []
        self._captured_samples = 0
        self._stream = None
        self._stopping = False
        self._sample_rate = SAMPLE_RATE
        self._lock = threading.Lock()
        self._snap_count = 0
        self._snap_rate = SAMPLE_RATE
        self._snap_chunks = []
        # Rolling RMS levels for the live waveform display.
        self.levels = deque(maxlen=40)

    def _reset_snapshot_cache(self):
        self._snap_count = 0
        self._snap_rate = self._sample_rate
        self._snap_chunks = []

    @property
    def active(self):
        return self._stream is not None and not self._stopping

    def switch_device(self, device):
        """Switch configured microphone when idle. Returns False if busy."""
        with self._lock:
            if self._stream is not None or self._stopping:
                return False
            self.device = device or None
            self._device_index = resolve_input_device(self.device)
            self.using_fallback = False
            self.active_device_name = self.device
            return True

    def start(self):
        with self._lock:
            if self._stream is not None:
                return
            self._frames = []
            self._captured_samples = 0
            self.overflow_count = 0
            self.levels.clear()
            self._reset_snapshot_cache()
            self._open_stream()

    def _open_candidates(self, candidates):
        """Try each candidate device index in order; returns True on open or
        raises the last error encountered."""
        last_err = None
        for idx in candidates:
            self._device_index = idx
            try:
                self._open_at_best_rate()
                return True
            except Exception as e:
                last_err = e
        if last_err is not None:
            raise last_err
        return False

    def _open_stream(self):
        """Open the configured mic; on failure refresh the device list and
        retry it once, then fall back to the system default (when allowed).
        Raises MicrophoneError when nothing can be opened."""
        candidates = resolve_input_candidates(self.device) if self.device else [None]
        self._device_index = candidates[0] if candidates else None
        # A configured name that matches no device records from the default.
        self.using_fallback = bool(self.device) and self._device_index is None
        if self.using_fallback and not self.fallback_to_default:
            raise MicrophoneError(
                f"Microphone '{self.device}' is not available any more",
                "Reconnect it, or pick another one in Settings > Microphone.")
        if self.using_fallback:
            _log.warning("microphone '%s' not found; using the system default",
                         self.device)
        try:
            self._open_candidates(candidates if candidates else [None])
            return
        except Exception as first:
            err = first
        if not self.fallback_to_default:
            raise explain_device_error(err, self.device) from err
        _log.warning("could not open %s (%s); refreshing the device list",
                     self.device or "default mic", err)
        if refresh_devices():
            candidates = resolve_input_candidates(self.device) if self.device else [None]
            self._device_index = candidates[0] if candidates else None
            self.using_fallback = (bool(self.device)
                                   and self._device_index is None)
            try:
                self._open_candidates(candidates if candidates else [None])
                _log.info("opened %s after refreshing the device list",
                          self.device or "default mic")
                return
            except Exception as e:
                err = e
        if self.device and self._device_index is not None:
            try:
                self._device_index = None
                self._open_at_best_rate()
                self.using_fallback = True
                _log.warning("microphone '%s' failed (%s); recording from the "
                             "system default instead", self.device, err)
                return
            except Exception as e:
                _log.error("default microphone failed too: %s", e)
        raise explain_device_error(err, self.device) from err

    def _open_at_best_rate(self):
        """Open the current device at 16 kHz, falling back to the device's
        native rate when the driver refuses 16 kHz (common on Windows)."""
        stream = None
        rate = SAMPLE_RATE
        try:
            try:
                stream = self._make_stream(SAMPLE_RATE)
            except Exception:
                native = self._native_rate()
                if native == SAMPLE_RATE:
                    raise
                stream = self._make_stream(native)
                rate = native
            stream.start()
        except Exception:
            # Never leave a half-open or failed stream attached, or every
            # later start() would silently no-op and dictation would stay
            # dead until restart.
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            self._stream = None
            raise
        self._stream = stream
        self._sample_rate = rate
        try:
            info = sd.query_devices(self._device_index, "input")
            self.active_device_name = (
                info.get("name") if isinstance(info, dict) else self.device
            ) or self.device
        except Exception:
            self.active_device_name = self.device

    def _make_stream(self, rate):
        return sd.InputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=self._device_index,
            callback=self._on_audio,
        )

    def _native_rate(self):
        try:
            info = sd.query_devices(self._device_index, "input")
            return int(info.get("default_samplerate") or SAMPLE_RATE)
        except Exception:
            return SAMPLE_RATE

    def _on_audio(self, indata, frames, time_info, status):
        # Guarded by the same lock stop()/abort() use: the callback thread
        # and the hotkey thread otherwise race on _frames, which can drop
        # the tail of a recording or crash np.concatenate mid-iteration.
        with self._lock:
            if self._stream is None:
                return
            if status and getattr(status, "input_overflow", False):
                self.overflow_count += 1
            max_samples = self.max_buffer_seconds * self._sample_rate
            if max_samples > 0 and self._captured_samples >= max_samples:
                return
            chunk = indata.copy()
            self._frames.append(chunk)
            self._captured_samples += len(chunk)
            self.levels.append(rms(chunk[:, 0]))

    def stop(self):
        """Stop capture and return the recording as a 16 kHz float32 numpy
        array, or None when nothing was captured."""
        with self._lock:
            if self._stream is None or self._stopping:
                return None
            self._stopping = True
            stream = self._stream
            rate = self._sample_rate
        # Stop/close outside the lock so any in-flight audio callback can
        # acquire self._lock, append its final frames, and exit without
        # deadlocking PortAudio's Pa_StopStream().
        try:
            try:
                stream.stop()
            except Exception as e:
                _log.warning("error stopping audio stream: %s", e)
            try:
                stream.close()
            except Exception as e:
                _log.warning("error closing audio stream: %s", e)
        finally:
            with self._lock:
                self._stream = None
                self._stopping = False
                frames, self._frames = self._frames, []
                self._captured_samples = 0
                overflows = self.overflow_count
                self._reset_snapshot_cache()
        if overflows:
            _log.warning("audio input overflowed %d callback(s)", overflows)
        if not frames:
            return None
        audio = np.concatenate(frames)[:, 0]
        if rate != SAMPLE_RATE:
            audio = resample(audio, rate, SAMPLE_RATE)
        return audio

    def snapshot(self):
        """Return the audio captured so far as a 16 kHz float32 array without
        stopping capture, or None when nothing has been captured yet.

        Incrementally caches already-resampled chunks so multi-minute live
        partials avoid repeating full-buffer concatenation and resampling.
        """
        with self._lock:
            if self._stream is None or self._stopping or not self._frames:
                return None
            frames = list(self._frames)
            rate = self._sample_rate
        if len(frames) < getattr(self, "_snap_count", 0) or rate != getattr(
            self, "_snap_rate", rate
        ):
            self._snap_count = 0
            self._snap_rate = rate
            self._snap_chunks = []
        new_frames = frames[self._snap_count:]
        if new_frames:
            delta = np.concatenate(new_frames)[:, 0]
            if rate != SAMPLE_RATE:
                delta = resample(delta, rate, SAMPLE_RATE)
            self._snap_chunks.append(delta)
            self._snap_count = len(frames)
        if not self._snap_chunks:
            return None
        if len(self._snap_chunks) == 1:
            return self._snap_chunks[0]
        return np.concatenate(self._snap_chunks)

    def abort(self):
        with self._lock:
            if self._stream is None or self._stopping:
                return
            self._stopping = True
            stream = self._stream
        try:
            try:
                stream.stop()
            except Exception as e:
                _log.warning("error aborting audio stream: %s", e)
            try:
                stream.close()
            except Exception as e:
                _log.warning("error closing aborted audio stream: %s", e)
        finally:
            with self._lock:
                self._stream = None
                self._stopping = False
                self._frames = []
                self._captured_samples = 0
                self._reset_snapshot_cache()
