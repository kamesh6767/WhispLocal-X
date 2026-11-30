"""Regression tests for Phase 2 reliability, safety, and leak fixes.

Covers:
- Non-blocking keyboard hook dispatch (recorder start/stop offloaded off hook)
- ChordMatcher physical key reconciliation when key-up events are swallowed
- Start rollback & stop exception recovery
- Password-field guard & focus recovery before text delivery
- Clipboard non-text preservation, sequence-number race guard, and sentinel cleanup
- Safe command repair ("update" never triggers "paste"), word-boundary suggest,
  and "play X in spotify" routing
- Tamil combining-mark boundaries in cleanup, styles, and history search
- COM pointer Release() in volume.py and timer cancellation in take limits
- Atomic history trimming, reload_config transcriber rebuild, and clean quit()
"""
import importlib.util
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "whisp"))

import chords  # noqa: E402
import cleanup  # noqa: E402
import commands  # noqa: E402
import editing  # noqa: E402
import history  # noqa: E402
import recovery  # noqa: E402
import styles  # noqa: E402
import volume  # noqa: E402

try:
    import inject  # noqa: E402
except ImportError:
    with mock.patch.dict(
        sys.modules, {"keyboard": mock.MagicMock(), "pyperclip": mock.MagicMock()}
    ):
        import inject  # noqa: E402

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None

if HAVE_NUMPY:
    _STUBS = {name: mock.MagicMock() for name in (
        "keyboard", "pyperclip", "pystray", "PIL", "PIL.Image",
        "PIL.ImageDraw", "sounddevice", "websockets",
    )}
    with mock.patch.dict(sys.modules, _STUBS):
        import app as app_mod
        import appcontext
        from adaptive import Adaptive


def _make_app(tmp, **config):
    a = app_mod.App.__new__(app_mod.App)
    a.config = {
        "hotkey": "right ctrl",
        "mode": "dictate",
        "remove_fillers": True,
        "capitalize_first": True,
        "context_styles": True,
        "sound_cues": False,
        "save_history": True,
        "retain_last_take": True,
        "max_take_seconds": 360,
        **config,
    }
    a.hotkey = a.config["hotkey"]
    a.adaptive = Adaptive(tmp, enabled=True)
    a.llm = mock.MagicMock()
    a.llm.configured.return_value = False
    a.overlay = mock.MagicMock()
    a.tray = None
    a.bridge = mock.MagicMock()
    a.ledger = recovery.Ledger()
    a.last_take = mock.MagicMock()
    a.transcriber = mock.MagicMock()
    a.recorder = mock.MagicMock()
    a.recorder.active = False
    a.recorder.device = None
    a.recorder._sample_rate = 16000
    a.incognito = False
    a.paused = False
    a.state = app_mod.IDLE
    a.task = "transcribe"
    a.active_key = None
    a.press_time = 0.0
    a.lock = threading.Lock()
    a._process_lock = threading.Lock()
    a._config_lock = threading.RLock()
    a._model_ready = threading.Event()
    a._ctx_future = None
    a._streamer = None
    a._take_id = 0
    a._take_timer = None
    a._hooks = []
    a._chords = []
    a._ctrl_queue = queue.Queue()
    a._ctrl_stop = threading.Event()
    a._ctrl_thread = None
    a._open_windows = {}
    return a


class ChordSyncTests(unittest.TestCase):
    def test_sync_releases_stuck_chord_when_os_swallows_keyup(self):
        m = chords.ChordMatcher("ctrl+windows")
        m.feed("down", "ctrl")
        self.assertEqual(m.feed("down", "left windows"), "press")
        self.assertTrue(m.active)
        # Simulate Windows Start Menu swallowing "left windows" key-up while ctrl stays down.
        edge = m.sync(lambda k: k == "ctrl")
        self.assertEqual(edge, "release")
        self.assertFalse(m.active)
        self.assertEqual(m.down, {"ctrl"})


class CommandSafetyTests(unittest.TestCase):
    def test_update_never_repairs_to_paste(self):
        e = commands.CommandEngine(build_index=False)
        self.assertIsNone(e._repair("update"))
        ok, msg = e.run("update")
        self.assertFalse(ok)
        self.assertNotIn("Pasted", msg)

    def test_valid_multiword_repairs_still_work(self):
        e = commands.CommandEngine(build_index=False)
        self.assertEqual(e._repair("oben chrome"), "open chrome")
        self.assertEqual(e._repair("cloze notepad"), "close notepad")
        self.assertEqual(e._repair("swith tab"), "switch tab")

    def test_tablet_does_not_trigger_tab_switch(self):
        e = commands.CommandEngine(build_index=False)
        self.assertIsNone(e._suggest("go to tablet"))

    def test_play_in_spotify_routes_to_spotify(self):
        self.assertEqual(
            commands.parse("play god's plan in spotify")[:2],
            ("play_music", ("god's plan", "spotify")),
        )
        self.assertEqual(
            commands.parse("play drag songs in my spotify app")[:2],
            ("play_music", ("drag songs", "spotify")),
        )

    def test_build_index_always_sets_ready_on_failure(self):
        e = commands.CommandEngine(build_index=False)
        e.index_ready.clear()
        with mock.patch("commands.os.walk", side_effect=OSError("walk failed")), \
                mock.patch("commands.subprocess.run", side_effect=OSError("ps failed")):
            e._build_index()
        self.assertTrue(e.index_ready.is_set())


class TamilUnicodeTests(unittest.TestCase):
    def test_tamil_combining_marks_do_not_break_word_boundaries(self):
        # Tamil virama / vowel signs must be treated as word-internal, not boundaries.
        text = "தமிழ் மற்றும் Python நன்றாக உள்ளது"
        out = cleanup.clean(text, {"remove_fillers": True, "dictionary": {"ழ்": "X"}})
        self.assertEqual(out, text)

    def test_history_tokenize_preserves_tamil_words(self):
        tokens = history.tokenize("வணக்கம் தமிழ்நாடு")
        self.assertEqual(tokens, ["வணக்கம்", "தமிழ்நாடு"])

    def test_formal_terminal_punct_handles_tamil_vowel_sign_ending(self):
        out = styles.apply("வணக்கம் நண்பரே", "formal", "email")
        self.assertTrue(out.endswith("."))


class ClipboardAndInjectTests(unittest.TestCase):
    def test_insert_skips_restore_if_clipboard_changed_during_wait(self):
        clip = {"v": "old"}
        pc = mock.MagicMock()
        pc.paste.side_effect = lambda: clip["v"]
        pc.copy.side_effect = lambda v: clip.__setitem__("v", v)
        kb = mock.MagicMock()
        seqs = iter([10, 11])  # sequence changed before restore
        with mock.patch.object(inject, "pyperclip", pc), \
                mock.patch.object(inject, "keyboard", kb), \
                mock.patch.object(inject, "_clipboard_has_non_text", return_value=False), \
                mock.patch.object(inject, "_clipboard_seq", side_effect=lambda: next(seqs)), \
                mock.patch.object(inject.time, "sleep"):
            inject.insert("dictated", {"insert_mode": "paste", "restore_clipboard": True})
        self.assertEqual(clip["v"], "dictated")

    def test_insert_preserves_non_text_clipboard_using_type_text(self):
        with mock.patch.object(inject, "_clipboard_has_non_text", return_value=True), \
                mock.patch.object(inject, "type_text") as typed, \
                mock.patch.object(inject.pyperclip, "copy") as copy_fn:
            inject.insert("hello", {"insert_mode": "paste", "restore_clipboard": True})
        typed.assert_called_once_with("hello")
        copy_fn.assert_not_called()

    def test_capture_selection_clears_sentinel_when_saved_is_none(self):
        clip = {"v": None}
        pc = mock.MagicMock()

        def fake_paste():
            if clip["v"] is None:
                raise RuntimeError("no text")
            return clip["v"]

        pc.paste.side_effect = fake_paste
        pc.copy.side_effect = lambda v: clip.__setitem__("v", v)
        with mock.patch.dict(sys.modules, {"keyboard": mock.MagicMock(), "pyperclip": pc}), \
                mock.patch.object(editing.time, "sleep"):
            sel = editing.capture_selection(wait=0.05)
        self.assertEqual(sel, "")
        self.assertEqual(clip["v"], "")


class VolumeComReleaseTests(unittest.TestCase):
    def test_current_and_set_release_com_pointer(self):
        p = mock.MagicMock()
        released = []

        def fake_vmethod(obj, idx, restype, *argtypes):
            if idx == 2:  # IUnknown::Release
                return lambda o: released.append((idx, o))
            return lambda *a, **k: 0

        with mock.patch("volume._endpoint_volume", return_value=p), \
                mock.patch("volume._vmethod", side_effect=fake_vmethod):
            volume.current_volume()
            volume.set_volume_level(50)
        self.assertEqual(released, [(2, p), (2, p)])


class RecoveryBoundsTests(unittest.TestCase):
    def test_truncated_header_returns_none_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            take = recovery.LastTake(d)
            os.makedirs(os.path.dirname(take.path), exist_ok=True)
            with open(take.path, "wb") as f:
                f.write(b"dummy")
            # Claim header length of 9999 bytes inside a tiny payload.
            bad_payload = recovery._MAGIC + b"\x0f\x27\x00\x00" + b"{}"
            with mock.patch.object(recovery, "unprotect", return_value=bad_payload):
                self.assertEqual(take.load(), (None, None))


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class AppReliabilityTests(unittest.TestCase):
    def test_hotkey_press_is_non_blocking_when_recorder_start_is_slow(self):
        with tempfile.TemporaryDirectory() as d:
            a = _make_app(d)
            started = threading.Event()

            def slow_start():
                time.sleep(0.25)
                started.set()

            a.recorder.start.side_effect = slow_start
            t0 = time.perf_counter()
            a.on_press("main")
            hook_dt = time.perf_counter() - t0
            self.assertLess(hook_dt, 0.08)
            self.assertTrue(started.wait(timeout=2.0))
            a.quit()
            self.assertIsNone(getattr(a, "_exit_timer", None))

    def test_start_recording_failure_rolls_back_state_and_active_key(self):
        with tempfile.TemporaryDirectory() as d:
            a = _make_app(d)
            a.state = app_mod.HOLDING
            a.active_key = "main"
            a.recorder.start.side_effect = OSError("busy")
            a._start_recording_impl("transcribe", 1)
            self.assertEqual(a.state, app_mod.IDLE)
            self.assertIsNone(a.active_key)

    def test_finish_recording_handles_recorder_stop_error(self):
        with tempfile.TemporaryDirectory() as d:
            a = _make_app(d)
            a.recorder.stop.side_effect = OSError("unplugged")
            a._finish_recording_impl("transcribe", 1)
            msg = a.overlay.post.call_args[0][0]
            self.assertEqual(msg[0], "message")
            self.assertFalse(msg[2])

    def test_deliver_refuses_paste_when_focus_moved_to_password_field(self):
        with tempfile.TemporaryDirectory() as d:
            a = _make_app(d)
            ctx = appcontext.Context("notepad.exe", "Doc", "Notepad", hwnd=10, secure=False)
            secure_cur = appcontext.Context(
                "chrome.exe", "Login", "Chrome_WidgetWin_1", hwnd=20, secure=True
            )
            clip = mock.MagicMock()
            with mock.patch.object(app_mod.appcontext, "capture", return_value=secure_cur), \
                    mock.patch.object(app_mod, "insert") as ins, \
                    mock.patch.dict(sys.modules, {"pyperclip": clip}):
                a._deliver("secret text", ctx)
            ins.assert_not_called()
            clip.copy.assert_called_once_with("secret text")

    def test_take_limit_cancels_prior_timer_instead_of_leaking(self):
        with tempfile.TemporaryDirectory() as d:
            a = _make_app(d, max_take_seconds=60)
            a._arm_take_limit(1)
            first = a._take_timer
            self.assertIsNotNone(first)
            a._arm_take_limit(2)
            self.assertTrue(first.finished.is_set())
            a._cancel_take_limit()
            self.assertIsNone(a._take_timer)

    def test_save_history_trims_atomically_without_leaving_tmp(self):
        with tempfile.TemporaryDirectory() as d:
            a = _make_app(d)
            hpath = os.path.join(d, "history.jsonl")
            with open(hpath, "w", encoding="utf-8") as f:
                for i in range(600):
                    f.write(f'{{"text": "line {i}"}}\n')
            with mock.patch.object(app_mod, "HISTORY_PATH", hpath), \
                    mock.patch.object(app_mod, "MAX_HISTORY_BYTES", 100):
                a._save_history("newest", "transcribe", 1.0, 0.2)
            with open(hpath, encoding="utf-8") as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 500)
            self.assertIn("newest", lines[-1])
            self.assertFalse(os.path.exists(hpath + ".tmp"))

    def test_reload_config_unloads_and_rebuilds_when_cpu_threads_changes(self):
        with tempfile.TemporaryDirectory() as d:
            a = _make_app(d)
            old_t = mock.MagicMock()
            old_t.model_name = "base"
            old_t.cpu_threads = 4
            a.transcriber = old_t
            new_cfg = {**a.config, "model": "base", "cpu_threads": 8}
            with mock.patch.object(app_mod.configio, "load_config", return_value=new_cfg), \
                    mock.patch.object(a, "_register_hotkeys"), \
                    mock.patch.object(a, "_preload_model"):
                a.reload_config()
            old_t.unload.assert_called_once()
            self.assertIsNot(a.transcriber, old_t)
            self.assertEqual(a.transcriber.cpu_threads, 8)

    def test_screenshot_creates_missing_pictures_dir_or_uses_onedrive(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(commands.CommandEngine, "_build_index"):
                eng = commands.CommandEngine()
            fake_img = mock.MagicMock()
            fake_pil = mock.MagicMock()
            fake_pil.ImageGrab.grab.return_value = fake_img
            with mock.patch("os.path.expanduser", return_value=d), \
                    mock.patch.dict(
                        sys.modules, {"PIL": fake_pil, "PIL.ImageGrab": fake_pil.ImageGrab}
                    ):
                ok, feedback = eng._execute("screenshot", None)
            self.assertTrue(ok)
            self.assertIn("Pictures", feedback)
            self.assertTrue(os.path.isdir(os.path.join(d, "Pictures")))
            fake_img.save.assert_called_once()
            saved_path = fake_img.save.call_args[0][0]
            self.assertIn("WhispLocalX-", saved_path)

    def test_live_log_command_repairs_enter_new_tab_and_phrase_loops(self):
        self.assertEqual(commands.parse("enter"), ("keys", "enter", None))
        self.assertEqual(commands.parse("open new tab open"), ("shortcut", "new tab", None))
        self.assertEqual(commands.parse("open windows open windows"), ("open_app", "windows", None))
        seg = type("S", (), {"text": "open firefox open firefox open firefox open firefox"})()
        import transcriber
        self.assertEqual(transcriber._join_segments([seg]), "open firefox")


if __name__ == "__main__":
    unittest.main()
