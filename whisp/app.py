"""WhispLocal — private, fully-offline voice dictation for Windows.

Hold the hotkey and speak; release to transcribe and insert at the cursor.
Quick-tap the hotkey to lock recording on; tap again to stop.
An optional second hotkey transcribes AND translates speech to English.
Everything — audio, models, history — stays on this machine.
"""
import ctypes
import json
import logging
import os
import queue
import socket
import sys
import threading
import time
import traceback

import keyboard

if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import appcontext
import chords
import configio
import cues
import editing
import logsetup
import obsidian
import planner
import snippets
import styles
import vad
from adaptive import Adaptive
from audio import SILENCE_RMS, Recorder, ac_rms, rms, scan_mics
from bridge import Bridge, PageProxy
from cleanup import clean
from commands import CommandEngine, heard_part, parse, speak
from inject import insert
from locallm import LocalLLM
from overlay import Overlay
from recovery import LastTake, Ledger
from resources import ResourceManager
from settings import HistoryWindow, SettingsWindow, StatsWindow
from streaming import StreamingTranscriber
from transcriber import Transcriber, has_expected_script
from tray import build_tray

PRODUCT_NAME = "WhispLocal X"
__version__ = "1.0.0"

HISTORY_PATH = os.path.join(APP_DIR, "history.jsonl")
LOG_PATH = os.path.join(APP_DIR, "whisp.log")
MAX_LOG_BYTES = 256 * 1024
MAX_HISTORY_BYTES = 1024 * 1024

TAP_THRESHOLD = 0.35  # seconds; shorter press = toggle mode
SINGLE_INSTANCE_PORT = 48917

# States
IDLE, HOLDING, LOCKED, STOPPING = "idle", "holding", "locked", "stopping"


class _LockedEngine:
    """Serialise live partials against the final transcription: skip a partial
    rather than hit the shared faster-whisper model from two threads at once."""

    def __init__(self, transcriber, lock):
        self._transcriber = transcriber
        self._lock = lock

    def transcribe(self, audio, **kw):
        if not self._lock.acquire(blocking=False):
            return "", None, None  # a real transcription holds the model; skip
        try:
            return self._transcriber.transcribe(audio, **kw)
        finally:
            self._lock.release()


def log(msg):
    """Write to whisp.log (rotating; see logsetup.py)."""
    logsetup.log_message(msg)


def rotate_log():
    """Set up rotating file logging (whisp.log + 3 backups of 1 MB)."""
    logsetup.setup_logging(APP_DIR)


def acquire_single_instance():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", SINGLE_INSTANCE_PORT))
        s.listen(1)
        return s
    except OSError:
        return None


class App:
    def __init__(self):
        rotate_log()
        self.version = __version__
        self.config = configio.load_config(APP_DIR)
        self.resources = ResourceManager(self.config)
        self.recorder = Recorder(self.config.get("input_device") or None)
        self.transcriber = Transcriber(
            self.config, resources=self.resources, on_status=self._on_model_status
        )
        self.adaptive = Adaptive(
            APP_DIR, enabled=self.config.get("adaptive_learning", True))
        # Optional local-LLM fallback for genuinely novel commands (off by
        # default; needs a model path in Settings). Runs in the background
        # only when every fast pattern match fails, so replies are never
        # slowed by it.
        self.llm = LocalLLM.from_config(self.config, resources=self.resources)
        # Browser bridge: a localhost WebSocket server the companion extension
        # connects to. Degrades to a no-op if 'websockets' is missing or the
        # bridge is disabled in config, so ("page", ...) commands just report a
        # hint and the desktop experience is unchanged.
        self.bridge = Bridge(APP_DIR, config=self.config, log=log)
        self.page = PageProxy(self.bridge)
        self.commands = CommandEngine(
            note_saver=self._save_note,
            profile_saver=self._save_profile,
            on_action=self._on_command,
            on_open_settings=self.open_settings,
            llm=(self.llm.understand if self.config.get("llm_enabled",
                                                        False) else None),
            on_llm_done=self._on_llm_done,
            phrase_learner=self._learn_llm_phrase,
            page=self.page)
        # Reinforcement: ambiguous app names resolve to the one used most.
        self.commands.usage = self.adaptive.app_counts
        # Phrases the user corrected in History (heard -> corrected).
        self.commands.set_learned_phrases(self.adaptive.command_phrases())
        self.overlay = Overlay(
            get_levels=lambda: list(self.recorder.levels),
            position=self.config.get("overlay_position", "bottom-center"))
        self.state = IDLE
        self.task = "transcribe"
        self.active_key = None
        self.paused = False
        self.press_time = 0.0
        self.lock = threading.Lock()
        # faster-whisper is shared: run transcriptions one at a time so two
        # quick dictations cannot interleave inserts or hit the model from
        # two threads at once.
        self._process_lock = threading.Lock()
        # Set once the model finishes (pre)loading; the mic scan waits on
        # this before showing its result so the startup "hide" from the
        # model thread cannot swallow the message.
        self._model_ready = threading.Event()
        self.hotkey = self.config.get("hotkey", "right ctrl")
        self.tray = None
        self._hooks = []
        # Multi-key hold chords ("ctrl+windows"): (matcher, key_id) pairs
        # fed from one raw keyboard hook.
        self._chords = []
        # Live partial transcription: created per-recording when enabled.
        self._streamer = None
        # Where the current take will land (app, category, text before the
        # caret), captured when recording starts.
        self._ctx_future = None
        self._take_id = 0
        self._take_timer = None
        self._config_lock = threading.RLock()
        self._ctrl_queue = queue.Queue()
        self._ctrl_stop = threading.Event()
        self._ctrl_thread = None
        self._in_mainloop = False
        self._exit_timer = None
        self._open_windows = {}
        # Never lose a dictation: the last take (DPAPI-encrypted) for
        # "Retry last recording", and the last inserted text.
        self.last_take = LastTake(APP_DIR)
        self.ledger = Ledger()
        # Incognito: nothing is saved, learned or retained while on.
        self.incognito = False
        self.last_preview = ""
        self._perf_samples = []  # recent (audio_s, proc_s) telemetry pairs

    # ----- config ---------------------------------------------------------
    def save_config(self, cfg):
        with self._config_lock:
            self.config = cfg
            configio.save_config(APP_DIR, cfg)

    def reload_config(self):
        try:
            with self._config_lock:
                self.config = configio.load_config(APP_DIR)
                self.hotkey = self.config.get("hotkey", "right ctrl")
                self._register_hotkeys()
                if getattr(self, "resources", None) is not None:
                    self.resources.update_config(self.config)

                device = self.config.get("input_device") or None
                if device != self.recorder.device:
                    with self.lock:
                        if not self.recorder.switch_device(device):
                            log("recording active; mic switch deferred")

                # Swap the transcriber under the pipeline lock so an in-flight
                # transcription never picks up a half-updated object mid-call.
                preload_needed = False
                res = getattr(self, "resources", None)
                with self._process_lock:
                    new_t = Transcriber(
                        self.config, resources=res, on_status=self._on_model_status
                    )
                    old_t = self.transcriber
                    rebuild = (
                        new_t.model_name != old_t.model_name
                        or new_t.cpu_threads != old_t.cpu_threads
                        or new_t.requested_backend != getattr(old_t, "requested_backend", "auto")
                        or new_t.requested_compute != getattr(old_t, "requested_compute", "auto")
                        or new_t.max_vram_mb != getattr(old_t, "max_vram_mb", 0)
                        or new_t.max_ram_mb != getattr(old_t, "max_ram_mb", 0)
                    )
                    if rebuild:
                        if hasattr(old_t, "unload"):
                            old_t.unload()
                        self.transcriber = new_t
                        preload_needed = True
                    else:
                        # Keep the loaded model; just adopt the new decode options,
                        # and restore registration to old_t so ResourceManager never drops it.
                        if res is not None:
                            res.register_stt(old_t)
                        old_t.language = new_t.language
                        old_t.beam_size = new_t.beam_size
                        old_t.script = new_t.script
                if not self.config.get("retain_last_take", True):
                    self.last_take.clear()
                self.adaptive.enabled = self.config.get("adaptive_learning", True)
                old_llm = self.llm
                if hasattr(old_llm, "unload"):
                    old_llm.unload()
                self.llm = LocalLLM.from_config(self.config, resources=res)
                self.commands.llm = (self.llm.understand
                                     if self.config.get("llm_enabled", False)
                                     else None)
                self.overlay.set_position(
                    self.config.get("overlay_position", "bottom-center"))
                if self.tray:
                    self.tray.update_menu()
            if preload_needed:
                threading.Thread(target=self._preload_model, daemon=True).start()
            log("config applied")
        except Exception as e:
            log(f"config reload failed: {e}")

    def set_model(self, name):
        cfg = dict(self.config)
        cfg["model"] = name
        self.save_config(cfg)
        self.reload_config()
        log(f"model switched to {name}")

    def _save_note(self, text):
        """Called by the command engine for 'take a note ...' commands."""
        return obsidian.save_note(self.config.get("obsidian_vault", ""), text)

    def _save_profile(self):
        """Write the learned profile to Obsidian and report a short summary."""
        summary = self.adaptive.profile_summary()
        vault = self.config.get("obsidian_vault", "")
        if vault:
            obsidian.save_profile(vault, summary)
        top = summary["top_apps"][0][0] if summary["top_apps"] else None
        parts = [f"I have handled {summary['commands_total']} commands"]
        if top:
            parts.append(f"you open {top} most")
        if vault:
            parts.append("I updated your profile in Obsidian")
        return True, ". ".join(parts)

    def _on_llm_done(self, ok, feedback):
        """Announce the result of a background local-LLM resolution, so
        the user learns what the novel phrase meant."""
        self.overlay.post(("message", feedback or "Done", ok))
        if ok and self.config.get("voice_replies", True):
            speak(feedback)
        log(f"llm command resolved: ok={ok} {feedback!r}")

    def _learn_llm_phrase(self, heard, canonical):
        """Persist a resolved command phrase so the same utterance resolves
        instantly next time without needing repair or a model call."""
        n = self.adaptive.learn_command(heard, canonical)
        if n:
            self.commands.set_learned_phrases(
                self.adaptive.command_phrases())
            log(f"learned command phrase: {heard!r} -> {canonical!r}")

    def _on_command(self, kind, arg, ok):
        """Learn from each executed command and refresh the profile note
        periodically so Obsidian stays current."""
        if not ok:
            return
        label = topic = None
        if kind in ("open_app", "open_web", "close_app", "download"):
            label = arg if isinstance(arg, str) else None
        elif kind == "order" and isinstance(arg, tuple):
            # Learn which ordering sites the user names, so ambiguous
            # site mentions resolve to the one used most.
            label = arg[1] if isinstance(arg[1], str) else None
        elif kind in ("search", "lookup", "market", "booking", "youtube"):
            topic = arg if isinstance(arg, str) else None
        elif kind == "site_search" and isinstance(arg, tuple):
            # "open youtube and search for X": the site is the label,
            # the query is the topic — both feed the learning profile.
            label, topic = arg[0] or None, arg[1] or None
        elif kind == "play_music" and isinstance(arg, tuple):
            topic = arg[0] or None
        self.adaptive.record_command(kind, label=label, topic=topic)
        vault = self.config.get("obsidian_vault", "")
        if vault and self.adaptive.command_total % 20 == 0:
            try:
                obsidian.save_profile(vault, self.adaptive.profile_summary())
            except Exception:
                pass

    def set_mode(self, mode):
        cfg = dict(self.config)
        cfg["mode"] = mode
        self.save_config(cfg)
        if self.tray:
            self.tray.update_menu()
        label = ("Voice control mode: speak commands"
                 if mode == "command" else "Dictation mode")
        self.overlay.post(("message", label, True))
        log(f"mode set to {mode}")

    def set_language(self, code):
        cfg = dict(self.config)
        cfg["language"] = code
        self.save_config(cfg)
        self.reload_config()
        log(f"language set to {code or 'auto'}")

    def teach_correction(self, original, corrected, task="transcribe"):
        """Learn from a History correction. Dictation corrections become
        word-level dictionary entries; command corrections become whole
        phrase mappings (heard -> corrected) the engine can resolve, so
        the same sentence works the next time it is said."""
        if task == "command":
            # History stores commands as "heard -> feedback"; extract the
            # heard phrase so it maps to the user's corrected command.
            heard = heard_part(original)
            # Only teach phrases that are themselves valid commands, so
            # the map never learns something the engine cannot resolve.
            if not parse(corrected):
                log(f"command correction ignored — {corrected!r} is not "
                    "a command")
                return 0
            n = self.adaptive.learn_command(heard, corrected)
            if n:
                self.commands.set_learned_phrases(
                    self.adaptive.command_phrases())
                log(f"learned command phrase: {heard!r} -> {corrected!r}")
            return n
        n = self.adaptive.learn_correction(original, corrected)
        if n:
            log(f"learned {n} correction(s)")
        return n

    def toggle_pause(self):
        self.paused = not self.paused
        if self.tray:
            self.tray.update_menu()

    def toggle_incognito(self):
        """While on: no history, no learning, no retained audio."""
        self.incognito = not self.incognito
        if self.incognito:
            self.last_take.clear()
        if self.tray:
            self.tray.update_menu()
        self.overlay.post(("message",
                           "Incognito on: nothing is saved" if self.incognito
                           else "Incognito off", True))
        log(f"incognito {'on' if self.incognito else 'off'}")

    def paste_last(self):
        """Insert the last dictation again (for when it landed in the
        wrong window or the paste was blocked)."""
        text = self.ledger.last()
        if not text:
            self.overlay.post(("message", "Nothing dictated yet", False))
            return

        def _run():
            time.sleep(0.25)  # let the tray menu close and focus return
            insert(text, self.config)
        threading.Thread(target=_run, daemon=True).start()

    def retry_last(self):
        """Re-run the last recording through the pipeline (after a failure,
        or with a different model or language)."""
        audio, meta = self.last_take.load()
        if audio is None or len(audio) == 0:
            self.overlay.post(("message", "No recent recording to retry",
                               False))
            return
        task = (meta or {}).get("task", "transcribe")
        if task not in ("transcribe", "translate"):
            task = "transcribe"
        self.overlay.post("transcribing")

        def _run():
            time.sleep(0.25)
            with self.lock:
                self._ctx_future = appcontext.capture_async(
                    read_text=self.config.get("read_context", True))
            self._process(audio, task)
        threading.Thread(target=_run, daemon=True).start()

    # ----- windows ----------------------------------------------------------
    def _open_singleton_window(self, key, factory):
        def _open():
            existing = getattr(self, "_open_windows", {}).get(key)
            if existing is not None:
                try:
                    if existing.win.winfo_exists():
                        existing.win.deiconify()
                        existing.win.lift()
                        existing.win.focus_force()
                        return
                except Exception:
                    pass
            win = factory()
            if not hasattr(self, "_open_windows"):
                self._open_windows = {}
            self._open_windows[key] = win
        self.overlay.call(_open)

    def open_settings(self):
        self._open_singleton_window(
            "settings", lambda: SettingsWindow(self.overlay.root, self))

    def open_history(self):
        self._open_singleton_window(
            "history", lambda: HistoryWindow(self.overlay.root, HISTORY_PATH, app=self))

    def open_stats(self):
        self._open_singleton_window(
            "stats", lambda: StatsWindow(self.overlay.root, HISTORY_PATH, app=self))

    def _record_perf(self, audio_s, proc_s, preview=""):
        samples = getattr(self, "_perf_samples", None)
        if samples is not None and audio_s > 0:
            samples.append((float(audio_s), float(proc_s)))
            if len(samples) > 50:
                del samples[:-50]
        if preview:
            self.last_preview = " ".join(preview.split())[:140]

    def status_snapshot(self):
        """Structured live state for Settings, Stats, and Tray UI."""
        tr = getattr(self, "transcriber", None)
        res = getattr(self, "resources", None)
        snap = res.snapshot() if res is not None else {}
        dev = getattr(tr, "active_device", None) if tr else None
        ct = getattr(tr, "active_compute_type", None) if tr else None
        fb_reason = getattr(tr, "fallback_reason", None) if tr else None
        err = getattr(tr, "last_error", None) if tr else None
        if dev and ct:
            backend_label = f"{dev.upper()} {ct.upper()}"
            if fb_reason:
                backend_label += " (fallback)"
        elif err is not None:
            backend_label = "Load error"
        else:
            req_b = getattr(tr, "requested_backend", "auto") if tr else "auto"
            backend_label = f"Not loaded ({req_b})"

        samples = getattr(self, "_perf_samples", [])
        last_audio_s, last_proc_s = samples[-1] if samples else (0.0, 0.0)
        total_audio = sum(a for a, _ in samples)
        total_proc = sum(p for _, p in samples)
        avg_proc = (total_proc / len(samples)) if samples else 0.0
        avg_rtf = (total_proc / total_audio) if total_audio > 0 else 0.0
        last_rtf = (last_proc_s / last_audio_s) if last_audio_s > 0 else 0.0

        rec = getattr(self, "recorder", None)
        mic_name = (
            (
                getattr(rec, "active_device_name", None)
                or getattr(rec, "device", None)
                or "System default"
            )
            if rec
            else "System default"
        )
        llm = getattr(self, "llm", None)
        err_msg = None
        if err is not None:
            um = getattr(err, "user_message", None)
            err_msg = um() if callable(um) else str(err)
        elif fb_reason:
            err_msg = fb_reason

        if getattr(self, "paused", False):
            rec_state = "paused"
        else:
            rec_state = getattr(self, "state", IDLE)

        return {
            "product": PRODUCT_NAME,
            "version": self.version,
            "recording_state": rec_state,
            "model_name": getattr(tr, "model_name", "base") if tr else "base",
            "model_loaded": bool(tr and getattr(tr, "loaded", False)),
            "backend_label": backend_label,
            "active_device": dev,
            "active_compute_type": ct,
            "fallback_reason": fb_reason,
            "error_message": err_msg,
            "gpu_detected": snap.get("gpu_detected", False),
            "gpu_name": (
                snap.get("gpu_name")
                or getattr(getattr(tr, "hardware", None), "gpu_name", None)
            ),
            "vram_used_mb": snap.get("vram_used_mb", 0),
            "vram_total_mb": snap.get("vram_total_mb", 0),
            "vram_free_mb": snap.get("vram_free_mb", 0),
            "ram_available_mb": snap.get("ram_available_mb", 0),
            "ram_total_mb": snap.get("ram_total_mb", 0),
            "process_rss_mb": snap.get("process_rss_mb", 0),
            "mic_name": mic_name,
            "mic_using_fallback": bool(getattr(rec, "using_fallback", False)) if rec else False,
            "mic_overflows": int(getattr(rec, "overflow_count", 0)) if rec else 0,
            "llm_status": llm.describe() if llm is not None else "Off",
            "llm_backend": getattr(llm, "backend", None) if llm else None,
            "last_preview": getattr(self, "last_preview", ""),
            "last_audio_s": round(last_audio_s, 2),
            "last_proc_s": round(last_proc_s, 2),
            "last_rtf": round(last_rtf, 3),
            "avg_proc_s": round(avg_proc, 2),
            "avg_rtf": round(avg_rtf, 3),
        }

    # ----- sounds -----------------------------------------------------------
    def _cue(self, name):
        cues.play(name, enabled=self.config.get("sound_cues", True))

    # ----- hotkey state machine ----------------------------------------------
    def _unhook_all(self):
        for h in getattr(self, "_hooks", []):
            try:
                keyboard.unhook(h)
            except (KeyError, ValueError):
                pass
        self._hooks = []
        self._chords = []

    def _register_hotkeys(self):
        # Re-registering removes the release handler; if a recording is in
        # flight it would never get its stop event — abort it first.
        with self.lock:
            if self.state != IDLE:
                self._cancel_take_limit()
                self._stop_streaming()
                self.recorder.abort()
                self.state = IDLE
                self.active_key = None
                self.overlay.post("hide")
        self._unhook_all()
        pairs = [(self.hotkey, "main")]
        for cfg_key, key_id in (("translate_hotkey", "translate"),
                                ("command_hotkey", "command"),
                                ("edit_hotkey", "edit")):
            key = (self.config.get(cfg_key) or "").strip()
            if key:
                pairs.append((key, key_id))
        for key, key_id in pairs:
            try:
                if chords.is_chord(key):
                    self._chords.append((chords.ChordMatcher(key), key_id))
                    continue
                self._hooks.append(keyboard.on_press_key(
                    key, lambda e, k=key_id: self.on_press(k), suppress=False))
                self._hooks.append(keyboard.on_release_key(
                    key, lambda e, k=key_id: self.on_release(k), suppress=False))
            except (ValueError, KeyError) as e:
                log(f"hotkey error for {key_id} ({key!r}): {e}")
                self.overlay.post(("message", f"Invalid hotkey '{key}' — fix in Settings", False))
        if self._chords:
            self._hooks.append(keyboard.hook(self._on_chord_event))

    @staticmethod
    def _is_key_physically_down(name):
        """Query Windows async key state when available, falling back to keyboard."""
        norm = chords.normalize(name)
        if sys.platform == "win32":
            vk_map = {
                "ctrl": (0x11,), "left ctrl": (0xA2,), "right ctrl": (0xA3,),
                "alt": (0x12,), "left alt": (0xA4,), "right alt": (0xA5,),
                "shift": (0x10,), "left shift": (0xA0,), "right shift": (0xA1,),
                "windows": (0x5B, 0x5C), "left windows": (0x5B,), "right windows": (0x5C,),
                "enter": (0x0D,), "escape": (0x1B,), "esc": (0x1B,),
                "space": (0x20,), "tab": (0x09,),
            }
            for i in range(1, 13):
                vk_map[f"f{i}"] = (0x6F + i,)
            vks = vk_map.get(norm)
            if vks is not None:
                try:
                    u32 = ctypes.windll.user32
                    return any(bool(u32.GetAsyncKeyState(vk) & 0x8000) for vk in vks)
                except Exception:
                    pass
        try:
            return bool(keyboard.is_pressed(norm))
        except Exception:
            return True

    def _hotkey_spec_for(self, key_id):
        if key_id == "main":
            return self.hotkey
        return (self.config.get(f"{key_id}_hotkey") or "").strip()

    def _is_hotkey_held(self, key_id):
        spec = self._hotkey_spec_for(key_id)
        if not spec:
            return False
        parts = chords.parse(spec) if chords.is_chord(spec) else [spec]
        return bool(parts) and all(self._is_key_physically_down(p) for p in parts)

    def _reset_chords(self):
        for matcher, _key_id in getattr(self, "_chords", []):
            matcher.reset()

    def _on_chord_event(self, event):
        """Raw key events -> chord press/release for multi-key hotkeys."""
        for matcher, key_id in self._chords:
            if event.event_type == "down" and matcher.active and self.state == IDLE:
                # Self-heal if Windows swallowed a prior key-up (e.g. Start Menu/UAC).
                matcher.sync(self._is_key_physically_down)
            edge = matcher.feed(event.event_type, event.name)
            if edge == "press":
                self.on_press(key_id)
            elif edge == "release":
                self.on_release(key_id)

    def _resolve_task(self, key_id):
        if key_id == "main":
            return ("command" if self.config.get("mode") == "command"
                    else "transcribe")
        return key_id  # "translate", "command" or "edit"

    def _ensure_controller(self):
        if getattr(self, "_ctrl_thread", None) is not None and self._ctrl_thread.is_alive():
            return
        if not hasattr(self, "_ctrl_queue"):
            return
        self._ctrl_stop.clear()
        self._ctrl_thread = threading.Thread(
            target=self._ctrl_loop, name="RecorderController", daemon=True)
        self._ctrl_thread.start()

    def _enqueue_ctrl(self, kind, payload=None):
        self._ensure_controller()
        self._ctrl_queue.put((kind, payload))

    def _ctrl_loop(self):
        """Execute blocking recorder start/stop work off the WH_KEYBOARD_LL hook thread."""
        while not self._ctrl_stop.is_set():
            timeout = 0.25 if self.state == HOLDING else 0.5
            try:
                kind, payload = self._ctrl_queue.get(timeout=timeout)
            except queue.Empty:
                if self.state == HOLDING:
                    self._check_holding_watchdog()
                continue
            if kind == "quit":
                return
            if kind == "start":
                task, take_id = payload
                self._start_recording_impl(task, take_id)
            elif kind == "finish":
                task, take_id = payload
                self._finish_recording_impl(task, take_id)
            elif kind == "overlay":
                self.overlay.post(payload)

    def _check_holding_watchdog(self):
        """Detect swallowed key-up events while HOLDING (e.g. Start Menu on Win key)."""
        with self.lock:
            if self.state != HOLDING or self.active_key is None:
                return
            key_id = self.active_key
        if not self._is_hotkey_held(key_id):
            for matcher, mid in getattr(self, "_chords", []):
                if mid == key_id:
                    matcher.sync(self._is_key_physically_down)
            self.on_release(key_id)

    def on_press(self, key_id):
        now = time.monotonic()
        with self.lock:
            if self.state == IDLE:
                if self.paused:
                    return
                self.state = HOLDING
                self.active_key = key_id
                self.task = self._resolve_task(key_id)
                self.press_time = now
                self._take_id += 1
                take_id = self._take_id
                task = self.task
            elif self.state == LOCKED and key_id == self.active_key:
                self.state = STOPPING  # release for this press is ignored
                self._cancel_take_limit()
                self._take_id += 1
                self._enqueue_ctrl("finish", (self.task, self._take_id))
                return
            else:
                return
        self._enqueue_ctrl("start", (task, take_id))

    def on_release(self, key_id):
        now = time.monotonic()
        with self.lock:
            if key_id != self.active_key:
                return
            if self.state == HOLDING:
                if now - self.press_time < TAP_THRESHOLD:
                    self.state = LOCKED
                    self._enqueue_ctrl("overlay", "locked")
                else:
                    self.state = IDLE
                    self.active_key = None
                    self._cancel_take_limit()
                    self._take_id += 1
                    self._enqueue_ctrl("finish", (self.task, self._take_id))
            elif self.state == STOPPING:
                self.state = IDLE
                self.active_key = None

    def _start_recording(self):
        """Legacy synchronous entry point (kept for direct callers/tests)."""
        self._take_id += 1
        self._start_recording_impl(self.task, self._take_id)

    def _start_recording_impl(self, task, take_id):
        with self.lock:
            if self.state == IDLE:
                return
        # Snapshot the target app before our own overlay appears. Reading
        # the text before the caret happens on a worker thread.
        self._ctx_future = appcontext.capture_async(
            read_text=(self.config.get("read_context", True)
                       and task in ("transcribe", "translate")))
        try:
            self.recorder.start()
        except Exception as e:
            with self.lock:
                self.state = IDLE
                self.active_key = None
                self._ctx_future = None
                self._reset_chords()
            log(f"mic error: {e}\n{traceback.format_exc()}")
            hint = getattr(e, "user_message", None)
            self.overlay.post(("message",
                               hint() if hint else
                               "Microphone error — check Settings → "
                               "Microphone and Windows privacy", False))
            return

        try:
            state = {"translate": "recording_translate",
                     "command": "recording_command",
                     "edit": "recording_edit"}.get(task, "recording")
            self.overlay.post(state)
            self._cue("edit" if task == "edit" else "start")
            self._start_streaming()
            self._arm_take_limit(take_id)
            log(f"recording on {self.recorder.device or 'default mic'} "
                f"@{self.recorder._sample_rate} Hz")
        except Exception as e:
            self.recorder.abort()
            with self.lock:
                self.state = IDLE
                self.active_key = None
                self._ctx_future = None
                self._reset_chords()
            log(f"recording setup error: {e}\n{traceback.format_exc()}")
            self.overlay.post("error")

    def _start_streaming(self):
        """Begin live partial transcription for this recording, if enabled."""
        self._streamer = None
        if not self.config.get("live_partials", False):
            return
        if self.task not in ("transcribe", "translate"):
            return
        self._streamer = StreamingTranscriber(
            self.recorder,
            _LockedEngine(self.transcriber, self._process_lock),
            lambda text: self.overlay.post(("partial", text)),
            hotwords_fn=self._hotwords,
            language=self.config.get("language") or None,
        )
        self._streamer.start(self.task)

    def _stop_streaming(self):
        if self._streamer is not None:
            self._streamer.stop()
            self._streamer = None

    def _cancel_take_limit(self):
        timer = getattr(self, "_take_timer", None)
        if timer is not None:
            timer.cancel()
            self._take_timer = None

    def _arm_take_limit(self, take_id=None):
        """Stop a forgotten locked recording after max_take_seconds, so a
        stuck key or an accidental lock cannot record forever."""
        self._cancel_take_limit()
        if take_id is None:
            self._take_id += 1
            take_id = self._take_id
        limit = float(self.config.get("max_take_seconds", 0) or 0)
        if limit <= 0:
            return
        timer = threading.Timer(limit, self._take_limit_hit, args=(take_id,))
        timer.daemon = True
        self._take_timer = timer
        timer.start()

    def _take_limit_hit(self, take_id):
        with self.lock:
            if take_id != self._take_id or self.state not in (HOLDING,
                                                               LOCKED):
                return
            log("take limit reached; stopping the recording")
            # IDLE (not STOPPING): a key still held down sends a release
            # that must be ignored, and a later press starts a new take.
            self.state = IDLE
            self.active_key = None
            self._reset_chords()
            self._cancel_take_limit()
            self._finish_recording()

    def _finish_recording(self):
        if hasattr(self, "_ctrl_queue"):
            self._take_id += 1
            self._enqueue_ctrl("finish", (self.task, self._take_id))
        else:
            self._finish_recording_impl(self.task, self._take_id)

    def _finish_recording_impl(self, task=None, _take_id=None):
        # Stop live partials before the final pass so they never race the model.
        task = task or self.task
        self._stop_streaming()
        self._cancel_take_limit()
        self._cue("stop")
        try:
            audio = self.recorder.stop()
        except Exception as e:
            log(f"mic stop error: {e}\n{traceback.format_exc()}")
            self.overlay.post(("message", "Microphone disconnected during recording", False))
            return
        if audio is None or len(audio) < 4000:  # < 0.25 s — ignore blips
            self.overlay.post("hide")
            return
        vad_res = vad.detect_speech(
            audio,
            threshold=float(self.config.get("vad_threshold", 0.45)),
            enabled=bool(self.config.get("vad_enabled", True)),
        )
        if not vad_res.has_speech:
            mic_lbl = (
                getattr(self.recorder, "active_device_name", None)
                or self.recorder.device
                or "default mic"
            )
            log(f"no voice detected ({vad_res.reason}, rms={vad_res.rms_level:.5f}, "
                f"ac={vad_res.ac_rms_level:.5f}) on {mic_lbl}")
            msg = (
                "No voice detected — is the mic on? Check Settings → Microphone and Windows privacy"
                if vad_res.reason == "silent_or_dc"
                else "No speech detected (background noise only)"
            )
            self.overlay.post(("message", msg, False))
            return
        speech_audio = vad_res.audio
        self.overlay.post({"translate": "translate", "command": "thinking",
                           "edit": "editing"}.get(task, "transcribing"))
        if task in ("transcribe", "translate"):
            self._retain(speech_audio, task)
        threading.Thread(
            target=self._process,
            args=(speech_audio, task, vad_res.vad_trimmed),
            daemon=True,
        ).start()

    def _retain(self, audio, task):
        """Keep this take (encrypted) so it can be retried from the tray."""
        if self.incognito or not self.config.get("retain_last_take", True):
            return

        def _run():
            try:
                self.last_take.save(audio, {"task": task})
            except Exception as e:
                log(f"could not retain take: {e}")
        threading.Thread(target=_run, daemon=True).start()

    def _context(self, timeout=0.4):
        future, self._ctx_future = self._ctx_future, None
        return future(timeout) if future else appcontext.Context()

    def _hotwords(self):
        """Recognition hints: your vocabulary list plus learned words, deduplicated."""
        seen = set()
        words = []
        raw_vocab = " ".join(self.config.get("vocabulary") or [])
        learned = self.adaptive.hotwords() or ""
        for tok in (raw_vocab + " " + learned).split():
            key = tok.lower()
            if key not in seen:
                seen.add(key)
                words.append(tok)
        return " ".join(words) or None

    # ----- pipeline -------------------------------------------------------
    def _process(self, audio, task, pre_trimmed=False):
        with self._process_lock:
            if task == "command":
                self._process_command(audio, pre_trimmed=pre_trimmed)
                return
            if task == "edit":
                self._process_edit(audio, pre_trimmed=pre_trimmed)
                return
            self._process_transcribe(audio, task, pre_trimmed=pre_trimmed)

    def _process_transcribe(self, audio, task, pre_trimmed=False):
        try:
            t0 = time.time()
            hot = self._hotwords()
            text, lang, prob = self.transcriber.transcribe(
                audio, task=task, hotwords=hot, pre_trimmed=pre_trimmed)
            # Auto-detection can falter on very short clips. Retry pinned to
            # the user's habitual language ONLY when output was empty or
            # confidence is very low without valid native script for `lang`.
            if task == "transcribe" and not self.config.get("language"):
                pref = self.adaptive.preferred_language()
                if pref and pref != lang:
                    should_retry = (
                        not (text or "").strip()
                        or (prob < 0.45 and not has_expected_script(text, lang))
                    )
                    if should_retry:
                        retry, r_lang, r_prob = self.transcriber.transcribe(
                            audio, task=task, hotwords=hot, language=pref,
                            pre_trimmed=pre_trimmed)
                        if retry and (
                            not (text or "").strip()
                            or float(r_prob or 0.0) >= float(prob or 0.0)
                            or has_expected_script(retry, pref)
                        ):
                            log(
                                f"language retry {lang}({prob:.2f}) -> "
                                f"{pref}({float(r_prob or 0.0):.2f})"
                            )
                            text, lang = retry, r_lang or pref
            raw = text
            ctx = self._context()
            text = self._format(text, ctx)
            if text:
                proc_s = time.time() - t0
                audio_s = len(audio) / 16000
                self._record_perf(audio_s, proc_s, preview=text)
                self._deliver(text, ctx)
                if task == "transcribe" and not self.incognito \
                        and not ctx.secure:
                    self.adaptive.record(text, lang)
                self._save_history(text, task, audio_s,
                                   proc_s, app=ctx.exe,
                                   raw=raw)
            else:
                self.overlay.post("hide")
        except Exception as e:
            log(f"pipeline error: {e}\n{traceback.format_exc()}")
            self._cue("error")
            self.overlay.post(("message", "Dictation failed. Tray > Retry "
                               "last recording", False))

    def _format(self, text, ctx):
        """Raw transcript -> final text for this app: cleanup, spoken
        shortcuts, the app's writing style, optional local-LLM polish, and
        fitting it to the text already before the caret."""
        cfg = dict(self.config)
        cfg["dictionary"] = {**(self.config.get("dictionary") or {}),
                             **self.adaptive.learned_dictionary}
        text = clean(text, cfg)
        if not text:
            return text
        text, exact = snippets.expand(text, self.config.get("snippets") or {})
        if exact:
            return text  # a spoken shortcut is inserted exactly as saved
        preset = "standard"
        if self.config.get("context_styles", True):
            preset = styles.resolve_preset(ctx.category, ctx.exe, self.config)
            text = styles.apply(text, preset, ctx.category, self.config)
        if (self.config.get("llm_polish") and self.llm.configured()
                and preset != "verbatim" and len(text.split()) >= 4):
            polished = self.llm.polish(text, preset)
            if polished:
                text = polished
        keep = list(self.config.get("vocabulary") or []) + list(
            (self.config.get("dictionary") or {}).values())
        text = planner.plan(text, ctx.before, keep_caps=keep)
        log(f"formatted for {ctx.label()} ({ctx.category}/{preset})")
        return text

    @staticmethod
    def _hwnd_pid(hwnd):
        if sys.platform != "win32" or not hwnd:
            return None
        try:
            pid = ctypes.c_uint32()
            ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            return pid.value
        except Exception:
            return None

    @staticmethod
    def _refocus_hwnd(hwnd):
        if sys.platform != "win32" or not hwnd:
            return False
        try:
            u = ctypes.windll.user32
            if not u.IsWindow(hwnd):
                return False
            if u.IsIconic(hwnd):
                u.ShowWindow(hwnd, 9)
            u.SwitchToThisWindow(hwnd, True)
            time.sleep(0.05)
            return u.GetForegroundWindow() == hwnd
        except Exception:
            return False

    def _deliver(self, text, ctx):
        """Insert at the cursor, or, when nothing can receive text (the
        desktop or taskbar is focused, or a password field), keep it on the
        clipboard instead of losing it or pasting into the wrong window."""
        self.ledger.record(text, ctx.exe)
        if not ctx.has_target:
            try:
                import pyperclip
                pyperclip.copy(text)
            except Exception:
                pass
            self._cue("copied")
            self.overlay.post(("message", "No text field focused: copied "
                               "to clipboard", True))
            return

        cur = appcontext.capture(read_text=False)
        if cur.hwnd and ctx.hwnd and cur.hwnd != ctx.hwnd:
            # Never paste into WhispLocal's own UI, or into the desktop/taskbar
            # if a transient popup stole focus: attempt to restore the target.
            if self._hwnd_pid(cur.hwnd) == os.getpid() or not cur.has_target:
                self._refocus_hwnd(ctx.hwnd)
                cur = appcontext.capture(read_text=False)
        if cur.secure:
            try:
                import pyperclip
                pyperclip.copy(text)
            except Exception:
                pass
            self._cue("copied")
            self.overlay.post(("message", "Password field focused: copied "
                               "to clipboard", True))
            return

        insert(text, self.config, wait_release=self._wait_hotkey_release)
        short_preview = " ".join(text.split())
        if len(short_preview) > 90:
            short_preview = short_preview[:87] + "…"
        self.overlay.post(("preview", short_preview) if short_preview else "done")

    def _wait_hotkey_release(self, timeout=1.5):
        """Synthetic Ctrl+C/Ctrl+V must not mix with a still-held hotkey
        (Alt+Ctrl+C is a different shortcut)."""
        keys = []
        for cfg_key in ("hotkey", "translate_hotkey", "command_hotkey", "edit_hotkey"):
            val = (self.config.get(cfg_key) or "").strip()
            if val:
                keys.extend(chords.parse(val) if chords.is_chord(val) else [val])
        if not keys:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if not any(self._is_key_physically_down(p) for p in keys):
                    return
            except Exception:
                return
            time.sleep(0.02)

    def _process_edit(self, audio, pre_trimmed=False):
        """Voice editing: transform the selection by a spoken instruction,
        or write new text at the cursor when nothing is selected."""
        try:
            t0 = time.time()
            ctx = self._context()
            instruction, _lang, _prob = self.transcriber.transcribe(
                audio, task="transcribe", hotwords=self._hotwords(),
                pre_trimmed=pre_trimmed)
            instruction = (instruction or "").strip()
            if not instruction:
                self.overlay.post("hide")
                return
            if ctx.secure:
                self.overlay.post(("message", "Editing is off in password "
                                   "fields", False))
                return
            self._wait_hotkey_release()
            selection = editing.capture_selection()
            if selection is None:
                self.overlay.post(("message", "Clipboard busy, try again",
                                   False))
                return
            if selection.strip():
                new, desc = editing.apply_rules(instruction, selection)
                if new is None and self.llm.configured():
                    self.overlay.post(("message", "Thinking (local LLM)",
                                       True))
                    new = self.llm.rewrite(instruction, selection)
                    desc = "rewritten"
                if new is None:
                    self.overlay.post(("message", "Didn't understand that "
                                       "edit. Set a local LLM in Settings "
                                       "for free-form edits", False))
                    return
            else:
                if not self.llm.configured():
                    self.overlay.post(("message", "Select text first (or "
                                       "set a local LLM to write new text)",
                                       False))
                    return
                self.overlay.post(("message", "Writing (local LLM)", True))
                new = self.llm.author(instruction, ctx.category)
                desc = "written"
                if not new:
                    self.overlay.post(("message", "The local LLM gave no "
                                       "answer", False))
                    return
            insert(new, self.config)
            self.ledger.record(new, ctx.exe)
            self._cue("done")
            self.overlay.post(("message", f"Edited: {desc}", True))
            log(f"edit: {instruction!r} -> {desc} ({len(new)} chars)")
            self._save_history(f"{instruction} -> {new}", "edit",
                               len(audio) / 16000, time.time() - t0, app=ctx.exe)
        except Exception as e:
            log(f"edit error: {e}\n{traceback.format_exc()}")
            self._cue("error")
            self.overlay.post("error")

    def _command_hotwords(self):
        """Bias command recognition toward command verbs and the user's own
        app names, so 'open obs' or 'close discord' transcribe cleanly."""
        from commands import _VERBS
        apps = [w for label in self.commands.app_index
                for w in label.split() if len(w) > 2][:60]
        extra = self.adaptive.hotwords() or ""
        return " ".join(list(_VERBS) + apps) + " " + extra

    def _process_command(self, audio, pre_trimmed=False):
        try:
            t0 = time.time()
            # Commands are English phrases; pinning the language makes
            # short utterances like "open chrome" far more reliable.
            text, _lang, _prob = self.transcriber.transcribe(
                audio, task="transcribe", language="en",
                hotwords=self._command_hotwords(),
                pre_trimmed=pre_trimmed)
            if not text:
                self.overlay.post("hide")
                return
            # Make sure the app index is built before resolving, so a command
            # right after startup does not miss an installed app.
            self.commands.wait_ready(3.0)
            ok, feedback = self.commands.run(text)
            log(f"command: {text!r} -> {ok} {feedback!r}")
            self.overlay.post(("message", feedback or "Done", ok))
            if self.config.get("voice_replies", True):
                speak(feedback)
            self._save_history(f"{text} -> {feedback}", "command",
                               len(audio) / 16000, time.time() - t0)
        except Exception as e:
            log(f"command error: {e}\n{traceback.format_exc()}")
            self.overlay.post("error")

    def _save_history(self, text, task, audio_secs, proc_secs, app="",
                      raw=None):
        if not self.config.get("save_history", True) or self.incognito:
            return
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "text": text,
            "task": task,
            "audio_s": round(audio_secs, 1),
            "processing_s": round(proc_secs, 1),
        }
        if app:
            entry["app"] = app
        if raw and raw != text:
            entry["raw"] = raw
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        try:
            if os.path.getsize(HISTORY_PATH) > MAX_HISTORY_BYTES:
                with open(HISTORY_PATH, encoding="utf-8") as f:
                    tail = f.readlines()[-500:]
                tmp = HISTORY_PATH + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    f.writelines(tail)
                os.replace(tmp, HISTORY_PATH)
        except OSError:
            pass

    # ----- lifecycle ------------------------------------------------------
    def quit(self):
        log("shutting down WhispLocal")
        self._cancel_take_limit()
        if hasattr(self, "_ctrl_stop"):
            self._ctrl_stop.set()
        if hasattr(self, "_ctrl_queue"):
            self._ctrl_queue.put(("quit", None))
        self._unhook_all()
        self._stop_streaming()
        self.recorder.abort()
        self.bridge.stop()
        if getattr(self, "resources", None) is not None:
            try:
                self.resources.unload_all(reason="quit")
            except Exception:
                pass
        if hasattr(self.transcriber, "unload"):
            try:
                self.transcriber.unload()
            except Exception:
                pass
        if hasattr(self.llm, "unload"):
            try:
                self.llm.unload()
            except Exception:
                pass
        self.overlay.post("quit")
        if self.tray:
            try:
                self.tray.stop()
            except Exception:
                pass
        logging.shutdown()
        # Safety net only while the main UI loop is unwinding from run()
        # in case a native extension hangs exit.
        if getattr(self, "_in_mainloop", False):
            t = threading.Timer(2.5, lambda: os._exit(0))
            t.daemon = True
            self._exit_timer = t
            t.start()

    def _on_model_status(self, stage, model_name):
        if stage == "downloading":
            msg = f"Downloading '{model_name}' model… (one-time)"
            self.overlay.post(("message", msg, True))

    def _preload_model(self):
        try:
            self.overlay.post("loading")
            self.transcriber.load()
            self.overlay.post("hide")
            dev = getattr(self.transcriber, "active_device", None) or "cpu"
            ct = getattr(self.transcriber, "active_compute_type", None) or "int8"
            log(f"model '{self.transcriber.model_name}' loaded on {dev} ({ct})")
            if getattr(self.transcriber, "fallback_reason", None):
                log(f"backend fallback: {self.transcriber.fallback_reason}")
        except Exception as e:
            log(f"model load failed: {e}\n{traceback.format_exc()}")
            hint = getattr(e, "user_message", None)
            self.overlay.post(("message", hint(), False) if hint else "error")
        finally:
            self._model_ready.set()

    def _auto_select_mic(self):
        """Background scan at startup: when no microphone is configured,
        pick the first device that delivers real audio above the silence
        threshold instead of trusting the (possibly dead) system default."""
        if not self.config.get("auto_select_mic", True):
            return
        if self.config.get("input_device"):
            return  # an explicit choice always wins
        try:
            log("auto mic scan: probing input devices...")
            found = scan_mics()
            # The user may have picked a device in Settings while the scan
            # ran — respect that instead of overwriting it.
            with self._config_lock:
                if self.config.get("input_device"):
                    return
                if found:
                    cfg = dict(self.config)
                    cfg["input_device"] = found
                    self.save_config(cfg)
            if found:
                # Swap under the same lock the hotkey state machine uses,
                # so a recording in flight cannot race the replacement.
                with self.lock:
                    if not self.recorder.active:
                        self.recorder = Recorder(found)
                log(f"auto mic scan: selected '{found}'")
            else:
                log("auto mic scan: no device delivered audio (muted, "
                    "privacy-blocked, or unplugged)")
            # Wait for the model to finish loading so its startup "hide"
            # lands first and cannot clear our result message.
            self._model_ready.wait(timeout=30)
            if found:
                self.overlay.post(("message", f"Mic found: {found}", True))
            else:
                self.overlay.post(("message",
                                   "No working mic found — check Settings "
                                   "and Windows privacy", False))
        except Exception as e:
            log(f"auto mic scan failed: {e}\n{traceback.format_exc()}")
            self.overlay.post("hide")

    def run(self):
        self._in_mainloop = True
        try:
            self._ensure_controller()
            self._register_hotkeys()
            self.tray = build_tray(self)
            threading.Thread(target=self.tray.run, daemon=True).start()
            threading.Thread(target=self._preload_model, daemon=True).start()
            threading.Thread(target=self._auto_select_mic, daemon=True).start()
            if self.config.get("bridge_enabled", True):
                self.bridge.start()
            log(f"WhispLocal X {__version__} started — hotkey: {self.hotkey}, "
                f"model: {self.transcriber.model_name}")
            self.overlay.run()  # tkinter main loop (main thread)
        finally:
            self._in_mainloop = False
            exit_timer = getattr(self, "_exit_timer", None)
            if exit_timer is not None:
                exit_timer.cancel()
                self._exit_timer = None


if __name__ == "__main__":
    logsetup.setup_logging(APP_DIR)
    guard = acquire_single_instance()
    if guard is None:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk()
        r.withdraw()
        messagebox.showinfo(
            "WhispLocal X",
            "WhispLocal X is already running — look for the mic icon "
            "in the system tray.")
        sys.exit(0)
    try:
        App().run()
    except Exception as e:  # pythonw has no console — surface fatal errors
        log(f"fatal: {e}\n{traceback.format_exc()}")
        try:
            import tkinter as tk
            from tkinter import messagebox
            r = tk.Tk()
            r.withdraw()
            messagebox.showerror(
                "WhispLocal X failed to start",
                f"{e}\n\nDetails are in whisp.log.")
        except Exception:
            pass
        sys.exit(1)
