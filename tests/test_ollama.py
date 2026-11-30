"""Phase 7 tests: Local-only Ollama integration via unified LocalLLM, loopback
privacy enforcement, graceful unavailability fallback, all 6 writing modes,
ResourceManager preemption, and optional live daemon verification.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "whisp"))

import configcheck  # noqa: E402
import hardware  # noqa: E402
import locallm  # noqa: E402
import resources  # noqa: E402


class _FakeHttpResp:
    def __init__(self, obj, status=200):
        self._bytes = json.dumps(obj).encode("utf-8")
        self.status = status

    def read(self):
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class LoopbackPrivacyTests(unittest.TestCase):
    def test_refuses_remote_and_cloud_endpoints(self):
        for bad in (
            "https://api.openai.com/v1",
            "http://192.168.1.50:11434",
            "http://10.0.0.2:11434",
            "http://ollama.example.com:11434",
            "ftp://127.0.0.1:11434",
        ):
            with self.assertRaises(ValueError):
                locallm.validate_local_url(bad)

            llm = locallm.LocalLLM(backend="ollama", ollama_model="qwen3.5:4b", ollama_url=bad)
            self.assertFalse(llm.configured())
            self.assertIn("Blocked unsafe URL", llm.describe())
            self.assertIsNone(llm.transform("grammar", "hello world"))

    def test_accepts_loopback_urls_and_config_validation_rejects_remote(self):
        for good in ("http://127.0.0.1:11434/", "http://localhost:11434", "http://[::1]:11434"):
            cleaned = locallm.validate_local_url(good)
            self.assertTrue(cleaned.startswith("http://"))
            self.assertFalse(cleaned.endswith("/"))

        cfg, problems = configcheck.validate_config(
            {"ollama_url": "https://api.anthropic.com"}, configcheck.FALLBACKS
        )
        self.assertEqual(cfg["ollama_url"], configcheck.FALLBACKS["ollama_url"])
        self.assertTrue(any("ollama_url" in p for p in problems))


class OllamaMockedIntegrationTests(unittest.TestCase):
    def test_backend_resolution_via_prefix_and_from_config(self):
        llm1 = locallm.LocalLLM("ollama:qwen3.5:4b")
        self.assertEqual(llm1.backend, "ollama")
        self.assertEqual(llm1.ollama_model, "qwen3.5:4b")
        self.assertTrue(llm1.configured())

        llm2 = locallm.LocalLLM.from_config({
            "llm_backend": "auto",
            "llm_model_path": "",
            "ollama_model": "qwen3.5:4b",
            "ollama_url": "http://localhost:11434",
        })
        self.assertEqual(llm2.backend, "ollama")
        self.assertEqual(llm2.ollama_url, "http://localhost:11434")

    def test_unavailable_ollama_degrades_gracefully_and_recovers(self):
        with mock.patch("urllib.request.urlopen", side_effect=ConnectionRefusedError("down")):
            self.assertFalse(locallm.ollama_available())
            self.assertEqual(locallm.list_ollama_models(), [])
            llm = locallm.LocalLLM("ollama:qwen3.5:4b")
            self.assertIsNone(llm.transform("grammar", "hello world"))
            self.assertFalse(llm.healthy())

        # Once daemon starts, LocalLLM recovers on next call without recreating object.
        def fake_open(req, timeout=5.0):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/tags"):
                return _FakeHttpResp({"models": [{"name": "qwen3.5:4b"}]})
            return _FakeHttpResp({"response": "Hello world."})

        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            out = llm.transform("grammar", "hello world")
        self.assertEqual(out, "Hello world.")
        self.assertTrue(llm.healthy())

    def test_strips_thinking_blocks_and_passes_think_false(self):
        captured = {}

        def fake_open(req, timeout=5.0):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/tags"):
                return _FakeHttpResp({"models": [{"name": "qwen3.5:4b"}]})
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHttpResp({
                "response": "<think>internal reasoning</think>\nI checked app.py today."
            })

        llm = locallm.LocalLLM("ollama:qwen3.5:4b")
        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            out = llm.transform("grammar", "i checked app.py today")
        self.assertEqual(out, "I checked app.py today.")
        self.assertFalse(captured["body"]["think"])

    def test_all_six_writing_modes_route_cleanly(self):
        seen_prompts = []

        def fake_open(req, timeout=5.0):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/api/tags"):
                return _FakeHttpResp({"models": [{"name": "qwen3.5:4b"}]})
            body = json.loads(req.data.decode("utf-8"))
            seen_prompts.append(body["prompt"])
            return _FakeHttpResp({"response": "Processed output."})

        llm = locallm.LocalLLM("ollama:qwen3.5:4b")
        modes = [
            ("grammar", "i has two bug in app.py", None),
            ("rewrite", "we should probably maybe do this soon", "make it direct"),
            (
                "summarize",
                "Long paragraph explaining architecture, audio capture, VAD, CUDA, and testing.",
                None,
            ),
            ("professional", "hey can u send the doc asap", None),
            (
                "technical",
                "the function takes a numpy array at 16k and outputs text and lang probability",
                None,
            ),
            ("code", "def calc sum a b return a plus b", None),
        ]
        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            for mode, text, instr in modes:
                res = llm.transform(mode, text, instruction=instr)
                self.assertEqual(res, "Processed output.")

        self.assertEqual(len(seen_prompts), 6)

    def test_tight_vram_preempts_ollama_with_keep_alive_zero(self):
        rm = resources.ResourceManager({"llm_concurrent_gpu": False})
        llm = locallm.LocalLLM("ollama:qwen3.5:4b", resources=rm)
        llm._session = {"kind": "ollama", "url": "http://127.0.0.1:11434", "model": "qwen3.5:4b"}
        posted = []

        def fake_post(base_url, payload, timeout=20.0):
            posted.append(payload)
            return {}

        gpu_prof = (True, "RTX 4060", 8188, 7600, 588, "596", "8.9")
        with mock.patch.object(hardware, "get_gpu_info", return_value=gpu_prof), \
             mock.patch.object(hardware, "get_system_memory", return_value=(16192, 6000)), \
             mock.patch.object(llm, "_ollama_post", side_effect=fake_post):
            with rm.speech_turn(need_vram_mb=700):
                self.assertFalse(llm.healthy())

        self.assertEqual(rm.preemptions, 1)
        self.assertTrue(any(p.get("keep_alive") == 0 for p in posted))


class LiveOllamaTests(unittest.TestCase):
    def test_live_qwen3_all_six_modes_and_unload(self):
        models = locallm.list_ollama_models(timeout=1.5)
        if not models:
            self.skipTest("local Ollama daemon unreachable in current execution environment")
        model = "qwen3.5:4b" if "qwen3.5:4b" in models else models[0]
        rm = resources.ResourceManager({})
        llm = locallm.LocalLLM(backend="ollama", ollama_model=model, resources=rm, timeout=45.0)
        try:
            outputs = {
                "grammar": llm.transform("grammar", "she go to office yesterday and check app.py"),
                "rewrite": llm.transform(
                    "rewrite", "make this crisp and clear please", instruction="make it concise"
                ),
                "summarize": llm.transform(
                    "summarize",
                    "WhispLocal X runs on CUDA FP16 with Silero VAD, preserves files on "
                    "localhost, and schedules speech before LLM.",
                ),
                "professional": llm.transform(
                    "professional", "hey sorry gonna be 10 min late for the sync"
                ),
                "technical": llm.transform(
                    "technical",
                    "the audio thread pushes 16khz mono pcm frames into a ring buffer "
                    "before silero vad trims silence",
                ),
                "code": llm.transform(
                    "code", "def snake_case add_numbers a b colon return a plus b"
                ),
            }
            for mode, val in outputs.items():
                err = llm._load_error
                self.assertTrue(
                    val and len(val) > 3,
                    f"empty {mode} output from Ollama {model} (err={err!r})",
                )
        finally:
            llm.unload()


if __name__ == "__main__":
    unittest.main()
