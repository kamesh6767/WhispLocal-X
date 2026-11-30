"""Phase 5 regression tests: Tamil & code-switching script protection,
hotword prioritization, punctuation/filename/time normalization, hallucination
filtering, and expanded GPU model choices.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy  # noqa: E402, F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "whisp"))

_STUBS = {name: mock.MagicMock() for name in (
    "keyboard", "pyperclip", "pystray", "PIL", "PIL.Image", "PIL.ImageDraw",
    "sounddevice", "websockets",
)}
with mock.patch.dict(sys.modules, _STUBS):
    import app as app_mod  # noqa: E402
    import appcontext  # noqa: E402
    import tray  # noqa: E402
    from adaptive import Adaptive  # noqa: E402
    from locallm import LocalLLM  # noqa: E402
    from recovery import Ledger  # noqa: E402

import cleanup  # noqa: E402
import configcheck  # noqa: E402
import settings  # noqa: E402
import styles  # noqa: E402
import transcriber  # noqa: E402


class CleanupPunctuationAndIndicTests(unittest.TestCase):
    CFG = {"remove_fillers": True, "capitalize_first": True}

    def test_preserves_filenames_and_domains_while_spacing_sentences(self):
        out = cleanup.clean(
            "check app.py and github.com.Next update config.json.", self.CFG)
        self.assertEqual(
            out, "Check app.py and github.com. Next update config.json.")

    def test_capitalizes_standalone_english_pronoun_i(self):
        out = cleanup.clean("i asked and i'm sure i've tested it.", self.CFG)
        self.assertEqual(out, "I asked and I'm sure I've tested it.")

    def test_spares_ie_flags_and_dotted_identifiers_from_pronoun_cap(self):
        out = cleanup.clean("run git -i or check file.i, i.e. fast.", self.CFG)
        self.assertEqual(out, "Run git -i or check file.i, i.e. fast.")

    def test_tamil_and_code_switched_spacing_and_vowel_signs(self):
        cfg = dict(self.CFG, dictionary={"clod": "Claude"})
        out = cleanup.clean("வணக்கம்,நான் clod check பண்ணேன்.", cfg)
        self.assertEqual(out, "வணக்கம், நான் Claude check பண்ணேன்.")


class StylesTimeAndSegmentationTests(unittest.TestCase):
    def test_dot_time_normalizes_before_am_pm(self):
        self.assertEqual(styles.normalize_times("meet at 3.30 pm tomorrow"),
                         "meet at 3:30 PM tomorrow")
        self.assertEqual(styles.normalize_times("Alarm set for 6.05 a.m. Today."),
                         "Alarm set for 6:05 AM. Today.")
        self.assertEqual(
            styles.apply("Hey team, meet at 3.30 pm.", "formal", "email", {}),
            "Hey, team, meet at 3:30 PM.",
        )

    def test_formal_spares_eg_from_over_capitalization(self):
        out = styles.apply("Use tools, e.g. hammers and nails", "formal", "email", {})
        self.assertEqual(out, "Use tools, e.g. hammers and nails.")


class HotwordsSegmentsAndTamilPrimerTests(unittest.TestCase):
    def test_compose_hotwords_prioritizes_user_and_deduplicates(self):
        merged = transcriber.compose_hotwords("KavinPR github obsidian WhispLocal")
        tokens = merged.split()
        self.assertEqual(tokens[0], "KavinPR")
        lowered = [t.lower() for t in tokens]
        self.assertEqual(lowered.count("github"), 1)
        self.assertEqual(lowered.count("whisplocal"), 1)
        self.assertIn("CTranslate2", tokens)
        self.assertIn("Ollama", tokens)

    def test_tamil_primer_supports_code_switching(self):
        ta_native = transcriber.SCRIPT_PRIMERS["ta"]
        self.assertTrue(transcriber.has_expected_script(ta_native, "ta"))
        self.assertIn("GitHub", ta_native)
        ta_roman = transcriber.ROMAN_PRIMERS["ta"]
        self.assertIn("meeting", ta_roman)

    def test_join_segments_suppresses_phantoms_and_duplicate_loops(self):
        seg = lambda txt, nsp=0.05, lp=-0.2: type(  # noqa: E731
            "S", (), {"text": txt, "no_speech_prob": nsp, "avg_logprob": lp})()

        # High no_speech + low logprob noise hallucination removed
        out = transcriber._join_segments([
            seg("Real words"),
            seg("Thanks for watching.", nsp=0.92, lp=-1.4),
        ])
        self.assertEqual(out, "Real words")

        # Isolated phantom filler dropped
        self.assertEqual(
            transcriber._join_segments([seg("Thank you for watching.", nsp=0.70, lp=-0.5)]),
            "",
        )

        # Adjacent repeated segment collapsed & leading punct attached
        out2 = transcriber._join_segments([
            seg("Hello world"),
            seg("hello world."),
            seg("!"),
            seg("Next line."),
        ])
        self.assertEqual(out2, "Hello world! Next line.")

    def test_pre_trimmed_uses_short_utterance_no_speech_threshold(self):
        model = mock.Mock()
        info = type("I", (), {"language": "en", "language_probability": 0.9})
        seg = type("S", (), {"text": "Yes"})()
        model.transcribe.return_value = ([seg], info)

        t = transcriber.Transcriber({"model": "base", "inference_backend": "cpu"})
        t._model = model
        txt, lang, _ = t.transcribe([0.1] * 8000, pre_trimmed=True)
        self.assertEqual((txt, lang), ("Yes", "en"))
        self.assertEqual(model.transcribe.call_args.kwargs.get("no_speech_threshold"), 0.72)


class AdaptiveRetryScriptProtectionTests(unittest.TestCase):
    def _make_app(self):
        tmp = tempfile.mkdtemp()
        a = app_mod.App.__new__(app_mod.App)
        a.config = configcheck.FALLBACKS.copy()
        a.config["sound_cues"] = False
        a.config["language"] = None
        a.adaptive = Adaptive(tmp, enabled=True)
        a.adaptive.record("English sentence one", "en")
        a.adaptive.record("English sentence two", "en")
        a.adaptive.record("English sentence three", "en")
        a.adaptive.record("English sentence four", "en")
        a.adaptive.record("English sentence five", "en")
        a.llm = LocalLLM("")
        a.overlay = mock.MagicMock()
        a.ledger = Ledger()
        a.last_take = mock.MagicMock()
        a.transcriber = mock.MagicMock()
        a.recorder = mock.MagicMock()
        a.incognito = False
        a.lock = threading.Lock()
        a._ctx_future = lambda timeout=0.4: appcontext.Context(
            "notepad", "Notes", "Notepad", hwnd=1
        )
        a._streamer = None
        a._take_id = 0
        a.state = app_mod.IDLE
        a.task = "transcribe"
        a._wait_hotkey_release = lambda timeout=1.5: None
        return a

    def test_tamil_code_switched_output_is_not_clobbered_by_english_habit(self):
        a = self._make_app()
        # Mixed Tamil + English detected as "ta" with medium confidence 0.52.
        a.transcriber.transcribe.return_value = ("நாளைக்கு meeting fix பண்ணு", "ta", 0.52)

        with mock.patch.object(app_mod, "insert") as ins, \
             mock.patch.object(a, "_save_history"):
            a._process_transcribe([0.1] * 16000, "transcribe", pre_trimmed=True)

        # Must NOT re-transcribe forced to "en" when valid Tamil script is present.
        a.transcriber.transcribe.assert_called_once()
        self.assertIn("நாளைக்கு", ins.call_args[0][0])

    def test_empty_first_pass_still_retries_with_preferred_language(self):
        a = self._make_app()
        a.transcriber.transcribe.side_effect = [
            ("", "ta", 0.30),
            ("Open Chrome", "en", 0.88),
        ]

        with mock.patch.object(app_mod, "insert") as ins, \
             mock.patch.object(a, "_save_history"):
            a._process_transcribe([0.1] * 16000, "transcribe", pre_trimmed=True)

        self.assertEqual(a.transcriber.transcribe.call_count, 2)
        self.assertEqual(ins.call_args[0][0], "Open Chrome")


class ModelCatalogAndTrayTests(unittest.TestCase):
    def test_settings_models_match_known_models_and_include_gpu_tiers(self):
        self.assertTrue(set(settings.MODELS) <= set(transcriber.KNOWN_MODELS))
        for m in ("small", "medium", "large-v3-turbo", "large-v3"):
            self.assertIn(m, settings.MODELS)
            self.assertIn(m, settings.MODEL_HINTS)

    def test_tray_languages_include_tamil(self):
        codes = {code for _, code in tray.LANGUAGE_CHOICES}
        self.assertIn("ta", codes)
        self.assertIn("en", codes)


if __name__ == "__main__":
    unittest.main()
