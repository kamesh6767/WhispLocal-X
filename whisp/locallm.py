"""Optional local-LLM fallback for the command brain.

When the fast pattern matcher fails on a genuinely novel phrase, an
optional local language model can restate the phrase as a canonical
command. That canonical command is then fed through the existing parser
and executor, so the LLM never executes anything directly and cannot
gain any capability the pattern matcher does not already have.

Why this cannot hurt reply latency:

- It is OFF by default and needs an explicit model path in Settings.
- It only runs AFTER every fast path (learned phrases, parse, repair,
  fuzzy suggest) has already failed.
- The LLM call happens on a background daemon thread with a timeout;
  the immediate reply ("not sure yet") is returned without waiting.
- The model's output is accepted only if parse() understands it;
  NONE, garbage, and timeouts are discarded silently.
- Successful resolutions are handed back to the app so the phrase can
  be learned (heard -> canonical) and resolve instantly next time.

Backends (both local, never a network call):

- llama.cpp: a GGUF model via the `llama-cpp-python` package.
- onnx: an ONNX text-generation model via `onnxruntime`, with a
  HuggingFace tokenizer (transformers / tokenizers) beside it.

Heavy imports (llama_cpp, onnxruntime, transformers) happen lazily,
only when a model is configured, so installing the optional packages
never affects the app until you opt in.
"""
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_TIMEOUT = 8.0  # seconds before a background attempt is abandoned
OLLAMA_DEFAULT_TIMEOUT = 20.0
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_SYSTEM = (
    "You map a spoken instruction to ONE canonical voice command from "
    "this fixed list. Reply with ONLY the canonical command, nothing "
    "else. If the instruction is not a computer command, reply exactly "
    "NONE.\n"
    "Canonical commands look like:\n"
    "open chrome, open notepad, close chrome, switch tab, switch to "
    "tab 3, open settings, open windows settings, volume up, volume "
    "down, set volume to 30, increase volume by 20, decrease volume "
    "by 10, mute, brightness up, set brightness to 50, increase "
    "brightness by 20, scroll up, search for python tutorial, search "
    "for lofi on youtube, search mr beast in youtube, google mr beast "
    "in youtube, look for mr beast in youtube, play despacito, open "
    "youtube and search for mr beast, "
    "take a note buy milk, order monster from instamart, add milk to "
    "cart on blinkit, what time is it, lock the screen, check battery, "
    "restart the computer, sleep, hibernate, take a screenshot, open "
    "a new tab, close this tab, press enter\n"
)


def build_prompt(phrase):
    """The few-shot instruction shown to the model."""
    return f"{_SYSTEM}\nInstruction: {phrase}\nCommand:"


def sanitize(text):
    """Clean the model's reply into a canonical command, or None when it
    refused / produced nothing useful."""
    t = (text or "").strip()
    t = re.sub(r"<think>.*?(?:</think>|$)", "", t, flags=re.S | re.I).strip()
    if not t:
        return None
    # Strip markdown fence markers and surrounding quotes. Only the
    # backticks themselves are removed — a trailing language tag is not
    # guessed, so the command text is never eaten.
    t = re.sub(r"^```\s*", "", t)
    t = t.strip("`\"' ")
    t = re.sub(r"\s+", " ", t).strip()
    # Some models answer "Command: open chrome" — take the part after the
    # label instead of treating the whole sentence as the command.
    m = re.match(r"^(?:command|canonical command|reply)\s*[:\-]\s*(.+)$",
                 t, re.I)
    if m:
        t = m.group(1).strip()
    if not t or t.upper() == "NONE":
        return None
    # Trailing sentence punctuation would make "what time is it?" fail to
    # parse; drop it. parse() re-validates everything anyway.
    t = t.rstrip(".!?")
    return t.strip() or None


def validate_local_url(url):
    """Ensure local LLM HTTP endpoints strictly point to loopback hosts.

    Guarantees transcripts never leave the local machine even if a config
    file is edited manually with a remote URL.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Ollama URL must not be empty")
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-local LLM endpoint '{raw}' — only loopback localhost URLs are allowed"
        )
    return raw.rstrip("/")


def list_ollama_models(url=DEFAULT_OLLAMA_URL, timeout=1.5):
    """Return installed local Ollama model tags, or [] if Ollama is offline."""
    try:
        clean = validate_local_url(url)
        with urllib.request.urlopen(f"{clean}/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m["name"] for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def ollama_available(url=DEFAULT_OLLAMA_URL, timeout=1.5):
    """True if local Ollama responds on its loopback API."""
    try:
        clean = validate_local_url(url)
        with urllib.request.urlopen(f"{clean}/api/tags", timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


class LocalLLM:
    def __init__(
        self,
        model_path="",
        timeout=None,
        resources=None,
        *,
        backend="auto",
        ollama_model="",
        ollama_url="",
    ):
        raw_path = (model_path or "").strip()
        path_ollama = ""
        if raw_path.lower().startswith("ollama:"):
            path_ollama = raw_path.split(":", 1)[1].strip()
            self.model_path = ""
        else:
            self.model_path = raw_path
        self._path_ollama_model = path_ollama
        self.backend_preference = (backend or "auto").strip().lower()
        self.ollama_model = (ollama_model or path_ollama or "").strip()
        self._url_error = None
        try:
            self.ollama_url = validate_local_url(ollama_url or DEFAULT_OLLAMA_URL)
        except ValueError as e:
            self.ollama_url = ""
            self._url_error = str(e)
        self.resources = resources
        self._explicit_timeout = timeout is not None
        self.timeout = (
            timeout
            if timeout is not None
            else (OLLAMA_DEFAULT_TIMEOUT if self.backend == "ollama" else DEFAULT_TIMEOUT)
        )
        # Reentrant: the daemon thread holds this lock for the whole
        # generation so two rapid novel commands cannot run concurrent
        # inferences on one session, while each call's timeout join still
        # bounds it individually.
        self._lock = threading.RLock()
        self._session = None
        self._load_error = None
        if self.resources is not None:
            self.resources.register_llm(self)

    @classmethod
    def from_config(cls, config, resources=None):
        cfg = config or {}
        return cls(
            cfg.get("llm_model_path", ""),
            resources=resources,
            backend=cfg.get("llm_backend", "auto"),
            ollama_model=cfg.get("ollama_model", ""),
            ollama_url=cfg.get("ollama_url", ""),
        )

    # ----- introspection --------------------------------------------------
    @property
    def backend(self):
        """Which engine this configuration targets ('ollama', 'llama', or 'onnx')."""
        if self._path_ollama_model or self.backend_preference == "ollama":
            return "ollama"
        if self.backend_preference in ("llama", "onnx"):
            return self.backend_preference
        p = self.model_path.lower()
        if p:
            if p.endswith(".onnx") or os.path.isdir(self.model_path):
                return "onnx"
            return "llama"
        if self.ollama_model:
            return "ollama"
        return "llama"

    def uses_gpu(self):
        """True when this LLM backend can allocate or compete for GPU VRAM."""
        return self.backend != "onnx"

    def configured(self):
        if self.backend == "ollama":
            return bool(self.ollama_model) and self._url_error is None
        return bool(self.model_path)

    def healthy(self):
        return self._session is not None

    def describe(self):
        """A one-line status for the Settings window."""
        if self._url_error:
            return f"Blocked unsafe URL: {self._url_error}"
        if not self.configured():
            return "No local model configured — LLM features are off."
        target = self.ollama_model if self.backend == "ollama" else self.backend
        if self._session is not None:
            return f"Connected ({self.backend}: {target}) — ready."
        if self._load_error:
            return f"Load error: {self._load_error}"
        return f"{self.backend} ({target}) configured — loads on demand."

    # ----- loading ----------------------------------------------------------
    def _load(self):
        """Load the model exactly once, lazily, under a lock."""
        if self._session is not None or self._load_error is not None:
            return
        with self._lock:
            if self._session is not None or self._load_error is not None:
                return
            try:
                if self.backend == "ollama":
                    self._session = self._load_ollama()
                elif self.backend == "onnx":
                    self._session = self._load_onnx()
                else:
                    self._session = self._load_llama()
            except Exception as e:
                self._load_error = str(e)

    def unload(self, timeout=1.0):
        """Release any loaded local LLM session from RAM/VRAM.

        Uses bounded lock acquisition so speech recognition preemption never
        hangs waiting behind an expired background generation thread.
        """
        acquired = (
            self._lock.acquire(timeout=timeout) if timeout is not None
            else self._lock.acquire()
        )
        sess = None
        try:
            if acquired or timeout is not None:
                sess = self._session
                self._session = None
                self._load_error = None
        finally:
            if acquired:
                self._lock.release()
        if sess is not None:
            if isinstance(sess, dict) and sess.get("kind") == "ollama":
                try:
                    self._ollama_post(
                        sess["url"],
                        {"model": sess["model"], "prompt": "", "stream": False, "keep_alive": 0},
                        timeout=1.5,
                    )
                except Exception:
                    pass
            close_fn = getattr(sess, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            del sess
            import gc
            gc.collect()

    def load(self):
        """Force the lazy model load (used by the Settings Test button)."""
        if self.backend == "ollama":
            self._load_error = None
        self._load()

    def _load_ollama(self):
        if self._url_error:
            raise ValueError(self._url_error)
        clean_url = validate_local_url(self.ollama_url)
        if not self.ollama_model:
            raise ValueError("No Ollama model name selected")
        try:
            with urllib.request.urlopen(f"{clean_url}/api/tags", timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(f"Ollama unavailable at {clean_url} ({e})") from e
        models = [m["name"] for m in data.get("models", []) if m.get("name")]
        if self.ollama_model not in models and f"{self.ollama_model}:latest" not in models:
            raise RuntimeError(
                f"Ollama model '{self.ollama_model}' not found locally "
                f"(available: {', '.join(models) or 'none'})"
            )
        return {"kind": "ollama", "url": clean_url, "model": self.ollama_model}

    def _load_llama(self):
        from llama_cpp import Llama
        # 4096 tokens leaves room for voice edits of a few paragraphs.
        return Llama(model_path=self.model_path, n_ctx=4096, verbose=False)

    def _load_onnx(self):
        import onnxruntime as ort
        model_path = self.model_path
        if os.path.isdir(model_path):
            model_path = os.path.join(model_path, "model.onnx")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"no model.onnx in {self.model_path}")
        session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"])
        tokenizer = None
        try:
            from transformers import AutoTokenizer
            tok_dir = os.path.dirname(model_path) or "."
            tokenizer = AutoTokenizer.from_pretrained(tok_dir)
        except Exception:
            pass  # raw onnxruntime without a tokenizer: handled at generate
        return {"session": session, "tokenizer": tokenizer}

    # ----- inference ---------------------------------------------------------
    def understand(self, phrase):
        """Restate `phrase` as a canonical command, or None.

        Blocking up to self.timeout (it is meant to run on a background
        thread). Any failure or refusal quietly returns None — the caller
        simply keeps the original "not sure" reply.
        """
        text = self.generate(build_prompt(phrase), max_tokens=48,
                             stop=["\n", "NONE"])
        return sanitize(text)

    def generate(self, prompt, max_tokens=48, stop=None, timeout=None,
                 persist_errors=True):
        """Raw completion for `prompt`, or None on refusal/error/timeout.
        Blocks up to `timeout` (default self.timeout). Text tasks pass
        persist_errors=False so one oversized selection cannot disable the
        model for everything else."""
        if not self.configured():
            return None
        wait = self.timeout if timeout is None else timeout
        if self.resources is not None:
            with self.resources.llm_turn(
                timeout=min(float(wait), 3.0), gpu_needed=self.uses_gpu()
            ) as granted:
                if not granted:
                    return None
                return self._generate_with_timeout(prompt, max_tokens, stop, wait, persist_errors)
        return self._generate_with_timeout(prompt, max_tokens, stop, wait, persist_errors)

    def _generate_with_timeout(self, prompt, max_tokens, stop, wait, persist_errors):
        result = {}

        def _run():
            # The lock is held for the whole generation (load + inference)
            # so concurrent calls serialize instead of two threads
            # hammering one session at once.
            with self._lock:
                if self.backend == "ollama" and not persist_errors:
                    self._load_error = None
                self._load()
                if self._session is None:
                    return
                try:
                    result["text"] = self._generate(prompt, max_tokens, stop, timeout=wait)
                except Exception as e:
                    result["error"] = str(e)

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(wait)
        if "error" in result:
            if persist_errors or self.backend == "ollama":
                # Keep Ollama availability error visible to Settings, while
                # letting load() / subsequent calls recover when started later.
                self._load_error = result["error"] if persist_errors else None
            return None
        return result.get("text")  # None when timed out

    def _task_timeout(self, timeout, default_floor):
        if timeout is not None:
            return timeout
        if self._explicit_timeout:
            return self.timeout
        return max(self.timeout, default_floor)

    # Text tasks used by voice editing, dictation polish, and writing modes.
    # Each returns cleaned text or None so callers always degrade cleanly.
    def rewrite(self, instruction, text, timeout=None):
        from editing import clean_llm_output, rewrite_prompt
        out = self.generate(rewrite_prompt(instruction, text),
                            max_tokens=max(64, len(text) // 2 + 96),
                            timeout=self._task_timeout(timeout, 25.0),
                            persist_errors=False)
        return clean_llm_output(out, original=text)

    def author(self, instruction, category="general", timeout=None):
        from editing import author_prompt, clean_llm_output
        out = self.generate(author_prompt(instruction, category),
                            max_tokens=320,
                            timeout=self._task_timeout(timeout, 25.0),
                            persist_errors=False)
        return clean_llm_output(out)

    def polish(self, text, preset, timeout=None):
        from editing import clean_llm_output, polish_prompt
        out = self.generate(polish_prompt(text, preset),
                            max_tokens=max(48, len(text) // 2 + 64),
                            stop=["\n\nDictated:", "\n\nText:"],
                            timeout=self._task_timeout(timeout, 12.0),
                            persist_errors=False)
        return clean_llm_output(out, original=text)

    def transform(self, mode, text, instruction=None, timeout=None):
        """Run one of the local writing modes: grammar, rewrite, summarize,
        professional, technical, or code."""
        wait = self._task_timeout(timeout, 25.0)
        if (mode or "").strip().lower() == "rewrite" and instruction:
            return self.rewrite(instruction, text, timeout=wait)
        from editing import clean_llm_output, transform_prompt
        out = self.generate(
            transform_prompt(mode, text),
            max_tokens=max(64, len(text) // 2 + 128),
            timeout=wait,
            persist_errors=False,
        )
        return clean_llm_output(out, original=text)

    @staticmethod
    def _ollama_post(base_url, payload, timeout=20.0):
        clean_url = validate_local_url(base_url)
        req = urllib.request.Request(
            f"{clean_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=max(1.0, float(timeout or 20.0))) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _generate_ollama(self, prompt, max_tokens=48, stop=None, timeout=None):
        sess = self._session
        payload = {
            "model": sess["model"],
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "2m",
            "options": {
                "temperature": 0.0,
                "num_predict": max(16, int(max_tokens)),
                "stop": list(stop) if stop else [],
            },
        }
        data = self._ollama_post(sess["url"], payload, timeout=timeout or self.timeout)
        return data.get("response", "")

    def _generate(self, prompt, max_tokens=48, stop=None, timeout=None):
        if self.backend == "ollama":
            return self._generate_ollama(prompt, max_tokens, stop, timeout=timeout)
        if self.backend == "onnx":
            return self._generate_onnx(prompt, max_tokens)
        return self._generate_llama(prompt, max_tokens, stop)

    def _generate_llama(self, prompt, max_tokens=48, stop=None):
        out = self._session.create_completion(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            stop=stop or [],
            echo=False)
        return out["choices"][0]["text"]

    def _generate_onnx(self, prompt, max_new=48):
        """Greedy decode with onnxruntime. Needs a tokenizer; without one
        the attempt fails cleanly (the caller keeps its normal reply)."""
        session = self._session["session"]
        tokenizer = self._session.get("tokenizer")
        if tokenizer is None:
            raise RuntimeError(
                "ONNX backend needs a HuggingFace tokenizer next to the "
                "model (tokenizer.json / transformers)")
        import numpy as np
        enc = tokenizer(prompt, return_tensors="np")
        ids = np.asarray(enc["input_ids"], dtype=np.int64)
        attn = enc.get("attention_mask")
        feed = {}
        for inp in session.get_inputs():
            if inp.name == "input_ids":
                feed["input_ids"] = ids
            elif inp.name == "attention_mask":
                feed["attention_mask"] = (
                    np.ones_like(ids) if attn is None else np.asarray(
                        attn, dtype=np.int64))
            elif inp.name == "position_ids":
                feed["position_ids"] = np.arange(ids.shape[1])[None, :]
            else:
                raise RuntimeError(f"unsupported model input: {inp.name}")
        if "input_ids" not in feed:
            raise RuntimeError("model has no input_ids input")
        eos = tokenizer.eos_token_id or 0
        prompt_len = ids.shape[1]
        for _ in range(max_new):
            out = session.run(None, feed)[0]
            logits = out[0, -1]
            nxt = int(np.argmax(logits))
            if nxt == eos:
                break
            ids = np.concatenate([ids, np.array([[nxt]], dtype=np.int64)],
                                 axis=1)
            if "attention_mask" in feed:
                feed["attention_mask"] = np.concatenate(
                    [feed["attention_mask"],
                     np.ones((1, 1), dtype=np.int64)], axis=1)
            if "position_ids" in feed:
                feed["position_ids"] = np.concatenate(
                    [feed["position_ids"],
                     np.array([[ids.shape[1] - 1]], dtype=np.int64)], axis=1)
            feed["input_ids"] = ids
        return tokenizer.decode(ids[0, prompt_len:], skip_special_tokens=True)
