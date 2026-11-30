"""Settings, History and Stats windows (tkinter). Opened from the tray
menu; always constructed on the tkinter main thread via Overlay.call()."""
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from overlay import POSITIONS

MODELS = [
    "tiny", "tiny.en", "base", "base.en", "small", "small.en",
    "medium", "medium.en", "distil-large-v3", "large-v3-turbo", "large-v3",
]
LANGUAGES = ["auto", "en", "hi", "es", "fr", "de", "it", "pt", "ru",
             "ja", "ko", "zh", "ar", "bn", "ta", "te", "mr", "gu", "ur", "pa"]

MODEL_HINTS = {
    "tiny": "fastest (~0.3 GB VRAM), lowest accuracy",
    "tiny.en": "fastest, English only",
    "base": "balanced (~0.4 GB VRAM), fast GPU/CPU",
    "base.en": "balanced, English only",
    "small": "accurate multilingual & Tamil (~0.9 GB VRAM)",
    "small.en": "accurate English (~0.9 GB VRAM)",
    "medium": "high accuracy (~2.0 GB VRAM), recommended for GPU",
    "medium.en": "high accuracy, English only (~2.0 GB VRAM)",
    "distil-large-v3": "very accurate fast English (~2.2 GB VRAM)",
    "large-v3-turbo": "best speed/accuracy GPU model (~2.4 GB VRAM)",
    "large-v3": "highest accuracy (~3.6 GB VRAM), GPU recommended",
}

CATEGORY_LABELS = [
    ("email", "Email (Outlook, Gmail…)"),
    ("chat", "Chat (Slack, Discord, WhatsApp…)"),
    ("ai_chat", "AI chats (ChatGPT, Claude…)"),
    ("code", "Code editors (VS Code, Cursor…)"),
    ("notes", "Notes (Obsidian, Notion…)"),
    ("docs", "Documents (Word, Google Docs…)"),
    ("terminal", "Terminals"),
    ("general", "Everything else"),
]


def list_input_devices():
    from audio import list_physical_input_devices
    return list_physical_input_devices()


def _pairs_to_text(mapping):
    return "".join(f"{k} => {v}\n" for k, v in (mapping or {}).items())


def _text_to_pairs(text):
    result = {}
    for line in text.splitlines():
        if "=>" in line:
            left, _, right = line.partition("=>")
            if left.strip() and right.strip():
                result[left.strip()] = right.strip()
    return result


def validate_hotkey(key):
    """True when every part of a key or chord ('ctrl+windows') is a key
    name the keyboard library knows."""
    import keyboard
    parts = [p.strip() for p in key.split("+") if p.strip()] or [key]
    try:
        for p in parts:
            keyboard.key_to_scan_codes(p)
    except ValueError:
        return False
    return True


class SettingsWindow:
    def __init__(self, root, app):
        import styles
        self.app = app
        cfg = app.config
        self.win = tk.Toplevel(root)
        self.win.title("WhispLocal X Settings")
        self.win.attributes("-topmost", True)
        self.win.resizable(False, False)
        outer = ttk.Frame(self.win, padding=10)
        outer.grid()
        nb = ttk.Notebook(outer)
        nb.grid(row=0, column=0)

        def tab(title):
            frame = ttk.Frame(nb, padding=12)
            nb.add(frame, text=title)
            return frame

        # ----- General ------------------------------------------------------
        f = tab("General")
        row = 0

        def label(parent, r, text):
            ttk.Label(parent, text=text).grid(row=r, column=0, sticky="w",
                                              pady=3)

        label(f, row, "Model")
        self.model = ttk.Combobox(f, values=MODELS, state="readonly", width=24)
        self.model.set(cfg.get("model", "base"))
        self.model.grid(row=row, column=1, sticky="w", pady=3)
        self.hint = ttk.Label(f, foreground="#666")
        self.hint.grid(row=row + 1, column=1, sticky="w")
        self.model.bind("<<ComboboxSelected>>", lambda e: self._hint())
        self._hint()
        row += 2

        label(f, row, "Language")
        self.language = ttk.Combobox(f, values=LANGUAGES, state="readonly",
                                     width=24)
        self.language.set(cfg.get("language") or "auto")
        self.language.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        label(f, row, "Indian languages output")
        self.script = ttk.Combobox(
            f, values=["native script", "roman (Hinglish style)"],
            state="readonly", width=24)
        self.script.set("roman (Hinglish style)"
                        if cfg.get("indic_script") == "roman"
                        else "native script")
        self.script.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        label(f, row, "Microphone")
        devices = ["System default"]
        try:
            devices += list_input_devices()
        except Exception:
            pass
        mic_row = ttk.Frame(f)
        mic_row.grid(row=row, column=1, sticky="w", pady=3)
        self.mic = ttk.Combobox(mic_row, values=devices, state="readonly",
                                width=34)
        self.mic.set(cfg.get("input_device") or "System default")
        self.mic.pack(side="left")
        self.scan_button = ttk.Button(mic_row, text="Scan for best…",
                                      width=13, command=self._scan_mic)
        self.scan_button.pack(side="left", padx=(6, 0))
        row += 1
        self.scan_status = ttk.Label(f, foreground="#666")
        self.scan_status.grid(row=row, column=1, sticky="w")
        row += 1

        self.hotkeys = {}
        for key, text, hint in [
            ("hotkey", "Dictation hotkey",
             "single key or chord, e.g. right ctrl, ctrl+windows"),
            ("translate_hotkey", "Translate-to-English hotkey",
             "(blank = disabled; e.g. f9, right alt)"),
            ("command_hotkey", "Voice control hotkey",
             '(blank = disabled; say "open chrome", "volume up"...)'),
            ("edit_hotkey", "Voice edit hotkey",
             '(blank = disabled; select text, hold, say "make it formal")'),
        ]:
            label(f, row, text)
            entry = ttk.Entry(f, width=26)
            entry.insert(0, cfg.get(key, "right ctrl" if key == "hotkey"
                                    else ""))
            entry.grid(row=row, column=1, sticky="w", pady=3)
            ttk.Label(f, text=hint, foreground="#666").grid(
                row=row + 1, column=1, sticky="w")
            self.hotkeys[key] = entry
            row += 2

        label(f, row, "Insert method")
        self.insert_mode = ttk.Combobox(
            f, values=["paste", "type"], state="readonly", width=24)
        self.insert_mode.set(cfg.get("insert_mode", "paste"))
        self.insert_mode.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        label(f, row, "On-screen bar position")
        self.overlay_pos = ttk.Combobox(
            f, values=list(POSITIONS), state="readonly", width=24)
        self.overlay_pos.set(cfg.get("overlay_position", "bottom-center"))
        self.overlay_pos.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        self.flags = {}

        def flags(parent, r, items):
            for key, text, default in items:
                var = tk.BooleanVar(master=self.win, value=bool(cfg.get(key, default)))
                ttk.Checkbutton(parent, text=text, variable=var).grid(
                    row=r, column=0, columnspan=2, sticky="w")
                self.flags[key] = var
                r += 1
            return r

        row = flags(f, row, [
            ("remove_fillers", "Remove filler words (um, uh…)", True),
            ("capitalize_first", "Auto-capitalize sentences", True),
            ("strip_trailing_period", "Strip trailing period (chat style)",
             False),
            ("sound_cues", "Sound cues on start/stop", True),
            ("auto_select_mic",
             "Auto-select a working microphone at startup", True),
            ("save_history", "Save dictation history", True),
            ("restore_clipboard", "Restore clipboard after paste", True),
            ("live_partials",
             "Show words live as I speak (experimental)", False),
            ("voice_replies", "Speak confirmations in voice control mode",
             True),
        ])

        # ----- Styles -----------------------------------------------------
        s = tab("Styles")
        row = 0
        row = flags(s, row, [
            ("context_styles",
             "Adapt my writing style to the app I'm typing in", True),
            ("read_context",
             "Look at the text before the cursor to fit spacing and "
             "capitals", True),
            ("spoken_commands",
             'Understand "new line", "bullet point", "scratch that"', True),
            ("smart_lists",
             'Turn "first…, then…, finally…" into numbered lists', True),
        ])
        ttk.Label(s, text="Style per kind of app", font=("Segoe UI", 9,
                                                          "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(10, 2))
        row += 1
        presets = cfg.get("style_presets") or {}
        self.presets = {}
        for cat, text in CATEGORY_LABELS:
            label(s, row, text)
            box = ttk.Combobox(s, values=list(styles.PRESETS),
                               state="readonly", width=14)
            box.set(presets.get(cat) or styles.DEFAULT_PRESETS[cat])
            box.grid(row=row, column=1, sticky="w", pady=2)
            self.presets[cat] = box
            row += 1
        ttk.Label(s, text="verbatim = exact words · casual = relaxed · "
                          "standard = cleaned · formal = full sentences · "
                          "concise = no filler", foreground="#666",
                  wraplength=430).grid(row=row, column=0, columnspan=2,
                                       sticky="w", pady=(2, 8))
        row += 1
        ttk.Label(s, text="Per-app overrides (one per line: app.exe name "
                          "=> preset, e.g. slack => formal)").grid(
            row=row, column=0, columnspan=2, sticky="w")
        row += 1
        self.app_styles = tk.Text(s, width=52, height=4, font=("Consolas", 9))
        self.app_styles.grid(row=row, column=0, columnspan=2, sticky="w")
        self.app_styles.insert("1.0", _pairs_to_text(cfg.get("app_styles")))
        row += 1

        # ----- Shortcuts & words -----------------------------------------------
        w = tab("Shortcuts & words")
        row = 0
        ttk.Label(w, text="Spoken shortcuts (trigger => text; {date} {time} "
                          "{day} and \\n allowed)").grid(
            row=row, column=0, sticky="w")
        row += 1
        self.snippets = tk.Text(w, width=56, height=6, font=("Consolas", 9))
        self.snippets.grid(row=row, column=0, sticky="w", pady=(2, 8))
        self.snippets.insert("1.0", _pairs_to_text(cfg.get("snippets")))
        row += 1
        ttk.Label(w, text="My vocabulary (names, jargon, product terms; one "
                          "per line) — always recognised").grid(
            row=row, column=0, sticky="w")
        row += 1
        self.vocab = tk.Text(w, width=56, height=5, font=("Consolas", 9))
        self.vocab.grid(row=row, column=0, sticky="w", pady=(2, 8))
        self.vocab.insert("1.0", "\n".join(cfg.get("vocabulary") or []))
        row += 1
        ttk.Label(w, text="Custom dictionary (one per line: heard => "
                          "replacement)").grid(row=row, column=0, sticky="w")
        row += 1
        self.dict_text = tk.Text(w, width=56, height=5, font=("Consolas", 9))
        self.dict_text.grid(row=row, column=0, sticky="w", pady=(2, 0))
        self.dict_text.insert("1.0", _pairs_to_text(cfg.get("dictionary")))

        # ----- Engine & Status --------------------------------------------
        e = tab("Engine & Status")
        status_box = ttk.LabelFrame(e, text="Live Engine, Hardware & Audio Status", padding=8)
        status_box.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self._status_vars = {}
        for sr, (skey, slabel) in enumerate([
            ("state", "Recording state"),
            ("model", "Speech model"),
            ("backend", "Inference backend"),
            ("gpu", "GPU & VRAM"),
            ("ram", "Memory (RAM / RSS)"),
            ("mic", "Active microphone"),
            ("llm", "Local LLM"),
            ("perf", "Performance"),
            ("preview", "Last preview"),
            ("notice", "Errors / fallback"),
        ]):
            ttk.Label(status_box, text=slabel, width=18).grid(row=sr, column=0, sticky="w", pady=1)
            lbl = ttk.Label(status_box, text="—", foreground="#444", wraplength=340)
            lbl.grid(row=sr, column=1, sticky="w", pady=1)
            self._status_vars[skey] = lbl

        stat_btns = ttk.Frame(status_box)
        stat_btns.grid(row=10, column=1, sticky="w", pady=(6, 0))
        ttk.Button(
            stat_btns, text="Refresh", width=9, command=self._refresh_status
        ).pack(side="left")
        ttk.Button(
            stat_btns, text="Unload models", width=14, command=self._unload_models
        ).pack(side="left", padx=6)

        cfg_box = ttk.LabelFrame(e, text="Speech Backend & Resource Limits", padding=8)
        cfg_box.grid(row=1, column=0, columnspan=2, sticky="ew")
        label(cfg_box, 0, "Inference backend")
        self.inference_backend = ttk.Combobox(
            cfg_box, values=["auto", "cuda", "cpu"], state="readonly", width=18)
        self.inference_backend.set(cfg.get("inference_backend", "auto"))
        self.inference_backend.grid(row=0, column=1, sticky="w", pady=2)

        label(cfg_box, 1, "Compute precision")
        self.compute_type = ttk.Combobox(
            cfg_box,
            values=["auto", "float16", "int8_float16", "int8", "float32"],
            state="readonly", width=18)
        self.compute_type.set(cfg.get("compute_type", "auto"))
        self.compute_type.grid(row=1, column=1, sticky="w", pady=2)

        label(cfg_box, 2, "Max VRAM budget (MiB, 0 = auto)")
        self.max_vram_mb = ttk.Spinbox(cfg_box, from_=0, to=32768, increment=256, width=8)
        self.max_vram_mb.set(cfg.get("max_vram_mb", 0))
        self.max_vram_mb.grid(row=2, column=1, sticky="w", pady=2)

        label(cfg_box, 3, "Max RAM budget (MiB, 0 = auto)")
        self.max_ram_mb = ttk.Spinbox(cfg_box, from_=0, to=65536, increment=512, width=8)
        self.max_ram_mb.set(cfg.get("max_ram_mb", 0))
        self.max_ram_mb.grid(row=3, column=1, sticky="w", pady=2)

        label(cfg_box, 4, "Idle unload timeout (s, 0 = stay loaded)")
        self.idle_unload_s = ttk.Spinbox(cfg_box, from_=0, to=3600, increment=30, width=8)
        self.idle_unload_s.set(cfg.get("model_idle_unload_seconds", 0))
        self.idle_unload_s.grid(row=4, column=1, sticky="w", pady=2)

        flags(cfg_box, 5, [
            ("vad_enabled", "Filter silence & noise with Silero VAD before transcription", True),
            ("llm_concurrent_gpu", "Allow local LLM and speech on GPU simultaneously", False),
        ])
        self._refresh_status()

        # ----- Advanced ---------------------------------------------------
        a = tab("Advanced")
        row = 0
        label(a, row, "Obsidian vault (for notes)")
        vault_row = ttk.Frame(a)
        vault_row.grid(row=row, column=1, sticky="w", pady=3)
        self.vault = ttk.Entry(vault_row, width=32)
        self.vault.insert(0, cfg.get("obsidian_vault", ""))
        self.vault.pack(side="left")
        ttk.Button(vault_row, text="Browse…", width=8,
                   command=self._pick_vault).pack(side="left", padx=4)
        row += 1

        label(a, row, "Accuracy (beam size 1–5)")
        self.beam = ttk.Spinbox(a, from_=1, to=5, width=6)
        self.beam.set(cfg.get("beam_size", 2))
        self.beam.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        label(a, row, "Stop a recording after (seconds)")
        self.max_take = ttk.Spinbox(a, from_=0, to=3600, increment=30,
                                    width=6)
        self.max_take.set(cfg.get("max_take_seconds", 360))
        self.max_take.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        label(a, row, "Local LLM backend")
        self.llm_backend = ttk.Combobox(
            a, values=["auto", "ollama", "llama", "onnx"], state="readonly", width=18)
        self.llm_backend.set(cfg.get("llm_backend", "auto"))
        self.llm_backend.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        label(a, row, "Ollama model (local only)")
        ol_row = ttk.Frame(a)
        ol_row.grid(row=row, column=1, sticky="w", pady=3)
        self.ollama_model = ttk.Combobox(ol_row, width=22)
        self.ollama_model.set(cfg.get("ollama_model", ""))
        self.ollama_model.pack(side="left")
        ttk.Button(
            ol_row, text="Scan", width=7, command=self._scan_ollama
        ).pack(side="left", padx=4)
        ttk.Button(ol_row, text="Test", width=6, command=self._test_llm).pack(side="left")
        row += 1

        label(a, row, "Ollama URL (loopback only)")
        self.ollama_url = ttk.Entry(a, width=30)
        self.ollama_url.insert(0, cfg.get("ollama_url", "http://127.0.0.1:11434"))
        self.ollama_url.grid(row=row, column=1, sticky="w", pady=3)
        row += 1

        # Optional GGUF/ONNX local model path.
        label(a, row, "Local GGUF / ONNX path")
        llm_row = ttk.Frame(a)
        llm_row.grid(row=row, column=1, sticky="w", pady=3)
        self.llm_path = ttk.Entry(llm_row, width=30)
        self.llm_path.insert(0, cfg.get("llm_model_path", ""))
        self.llm_path.pack(side="left")
        ttk.Button(llm_row, text="Browse…", width=8,
                   command=self._pick_llm).pack(side="left", padx=4)
        row += 1
        self.llm_status = ttk.Label(
            a, foreground="#666",
            text="(optional) Ollama tag (recommended), GGUF file, or ONNX folder")
        self.llm_status.grid(row=row, column=1, sticky="w")
        row += 1
        row = flags(a, row, [
            ("llm_enabled",
             "Use the local LLM for commands I don't recognize yet", False),
            ("llm_polish",
             "Polish dictations with the local LLM (slower)", False),
            ("adaptive_learning",
             "Learn my vocabulary and languages (stored locally)", True),
            ("retain_last_take",
             "Keep my last recording (encrypted) so I can retry it", True),
        ])

        btns = ttk.Frame(outer)
        btns.grid(row=1, column=0, pady=(10, 0), sticky="e")
        ttk.Button(btns, text="Save & Apply", command=self.save).pack(
            side="left", padx=4)
        ttk.Button(btns, text="Cancel", command=self.win.destroy).pack(
            side="left")

    def _refresh_status(self):
        snap_fn = getattr(self.app, "status_snapshot", None)
        snap = snap_fn() if callable(snap_fn) else {}
        if not snap:
            return
        state = str(snap.get("recording_state", "idle")).upper()
        self._status_vars["state"].config(text=state, foreground="#222")
        loaded = "loaded" if snap.get("model_loaded") else "standby (lazy load)"
        self._status_vars["model"].config(
            text=f"{snap.get('model_name', 'base')} — {loaded}", foreground="#222")
        self._status_vars["backend"].config(
            text=snap.get("backend_label", "Not loaded"),
            foreground="#b70" if snap.get("fallback_reason") else "#2a7")
        if snap.get("gpu_detected"):
            vram_txt = (
                f"{snap.get('gpu_name') or 'NVIDIA GPU'} — "
                f"{snap.get('vram_used_mb', 0)} / {snap.get('vram_total_mb', 0)} MiB used"
            )
            self._status_vars["gpu"].config(text=vram_txt, foreground="#222")
        else:
            self._status_vars["gpu"].config(
                text="No CUDA GPU detected (CPU mode)", foreground="#666"
            )
        self._status_vars["ram"].config(
            text=(f"{snap.get('ram_available_mb', 0)} / {snap.get('ram_total_mb', 0)} MiB free "
                  f"(app RSS: {snap.get('process_rss_mb', 0)} MiB)"),
            foreground="#222")
        mic_txt = snap.get("mic_name") or "System default"
        if snap.get("mic_using_fallback"):
            mic_txt += " (fallback to default)"
        if snap.get("mic_overflows"):
            mic_txt += f" · {snap['mic_overflows']} overflows"
        self._status_vars["mic"].config(
            text=mic_txt, foreground="#b70" if snap.get("mic_using_fallback") else "#222")
        self._status_vars["llm"].config(text=snap.get("llm_status", "Off"), foreground="#444")
        if snap.get("last_audio_s"):
            perf_txt = (
                f"Last: {snap.get('last_proc_s', 0):.2f}s for "
                f"{snap.get('last_audio_s', 0):.1f}s audio "
                f"(RTF {snap.get('last_rtf', 0):.3f}x · avg {snap.get('avg_proc_s', 0):.2f}s)"
            )
        else:
            perf_txt = "No dictations recorded in this session yet"
        self._status_vars["perf"].config(text=perf_txt, foreground="#444")
        self._status_vars["preview"].config(
            text=snap.get("last_preview") or "(none yet)", foreground="#444")
        err = snap.get("error_message")
        self._status_vars["notice"].config(
            text=err or "None — healthy",
            foreground="#c44" if err else "#2a7")

    def _unload_models(self):
        res = getattr(self.app, "resources", None)
        if res is not None:
            res.unload_all(reason="settings")
        elif hasattr(self.app.transcriber, "unload"):
            self.app.transcriber.unload()
        self._refresh_status()

    def _scan_ollama(self):
        from locallm import list_ollama_models
        url = self.ollama_url.get().strip() or "http://127.0.0.1:11434"
        self.llm_status.config(text="Scanning local Ollama…", foreground="#666")

        def _run():
            models = list_ollama_models(url=url, timeout=2.0)
            self.app.overlay.call(lambda: self._ollama_scan_done(models))

        threading.Thread(target=_run, daemon=True).start()

    def _ollama_scan_done(self, models):
        if not self.win.winfo_exists():
            return
        if models:
            self.ollama_model["values"] = models
            if not self.ollama_model.get().strip():
                self.ollama_model.set(models[0])
            self.llm_status.config(
                text=f"Found {len(models)} Ollama model(s): {', '.join(models)}",
                foreground="#2a7")
        else:
            self.llm_status.config(
                text="Ollama not reachable locally or no models pulled.",
                foreground="#c44")

    def _hint(self):
        self.hint.config(text=MODEL_HINTS.get(self.model.get(), ""))

    def _scan_mic(self):
        """Probe every input device off the UI thread and offer the first
        working one. Results are marshaled back onto the tkinter thread
        via the app's overlay queue (the codebase's thread-safe pattern)."""
        from audio import scan_mics
        self.scan_button.config(state="disabled", text="Scanning…")
        self.scan_status.config(text="Probing input devices… (a few seconds)",
                                foreground="#666")

        def _run():
            name = scan_mics()
            self.app.overlay.call(lambda: self._scan_done(name))

        threading.Thread(target=_run, daemon=True).start()

    def _scan_done(self, name):
        # The window may have been closed while the scan ran — never touch
        # dead widgets, or tkinter raises TclError inside its main loop.
        if not self.win.winfo_exists():
            return
        self.scan_button.config(state="normal", text="Scan for best…")
        self.scan_status.config(
            text=(f"Selected: {name} (press Save to apply)" if name else
                  "No working mic found — check Windows mic privacy"),
            foreground="#2a7" if name else "#c44")
        if name:
            self.mic.set(name)

    def _pick_llm(self):
        path = filedialog.askopenfilename(
            parent=self.win, title="Select a local LLM model",
            filetypes=[("GGUF model", "*.gguf"),
                       ("ONNX model", "*.onnx"),
                       ("All files", "*.*")])
        if path:
            self.llm_path.delete(0, "end")
            self.llm_path.insert(0, os.path.normpath(path))
            self._test_llm()

    def _test_llm(self):
        """Load the configured model off the UI thread and report the
        result — the same thread-safe pattern as the mic scan."""
        from locallm import LocalLLM
        llm_cfg = {
            "llm_model_path": self.llm_path.get().strip(),
            "llm_backend": self.llm_backend.get(),
            "ollama_model": self.ollama_model.get().strip(),
            "ollama_url": self.ollama_url.get().strip() or "http://127.0.0.1:11434",
        }
        llm = LocalLLM.from_config(llm_cfg)
        if not llm.configured():
            self.llm_status.config(
                text=llm.describe() if getattr(llm, "_url_error", None)
                else "Select an Ollama model or enter a GGUF/ONNX path first.",
                foreground="#c44",
            )
            return
        self.llm_status.config(text="Checking local model…", foreground="#666")

        def _run():
            llm.load()  # force lazy load / Ollama daemon verification
            self.app.overlay.call(lambda: self._llm_done(llm))

        threading.Thread(target=_run, daemon=True).start()

    def _llm_done(self, llm):
        if not self.win.winfo_exists():
            return
        ok = llm.healthy()
        self.llm_status.config(text=llm.describe(),
                               foreground="#2a7" if ok else "#c44")

    def _pick_vault(self):
        path = filedialog.askdirectory(
            parent=self.win, title="Select your Obsidian vault folder")
        if path:
            self.vault.delete(0, "end")
            self.vault.insert(0, os.path.normpath(path))

    def save(self):
        import styles
        keys = {k: e.get().strip().lower() for k, e in self.hotkeys.items()}
        names = {"hotkey": "Dictation hotkey",
                 "translate_hotkey": "Translate hotkey",
                 "command_hotkey": "Voice control hotkey",
                 "edit_hotkey": "Voice edit hotkey"}
        for key, k in keys.items():
            if k and not validate_hotkey(k):
                messagebox.showerror(
                    "WhispLocal X", f"{names[key]} '{k}' is not a valid key "
                    "name.", parent=self.win)
                return
        if not keys["hotkey"]:
            messagebox.showerror("WhispLocal X",
                                 "Dictation hotkey cannot be empty.",
                                 parent=self.win)
            return
        used = [k for k in keys.values() if k]
        if len(used) != len(set(used)):
            messagebox.showerror("WhispLocal X",
                                 "Each hotkey must be a different key.",
                                 parent=self.win)
            return

        app_styles = {}
        for name, preset in _text_to_pairs(
                self.app_styles.get("1.0", "end")).items():
            if preset.lower() not in styles.PRESETS:
                messagebox.showerror(
                    "WhispLocal X", f"Unknown style '{preset}' for {name}. "
                    f"Use one of: {', '.join(styles.PRESETS)}.",
                    parent=self.win)
                return
            name = name.lower()
            app_styles[name[:-4] if name.endswith(".exe") else name] = \
                preset.lower()

        from locallm import validate_local_url
        raw_ol_url = self.ollama_url.get().strip() or "http://127.0.0.1:11434"
        try:
            clean_ol_url = validate_local_url(raw_ol_url)
        except ValueError as err:
            messagebox.showerror("WhispLocal X", str(err), parent=self.win)
            return

        def _spin_int(widget, lo, hi, default):
            try:
                return max(lo, min(hi, int(float(widget.get() or default))))
            except ValueError:
                return default

        cfg = dict(self.app.config)
        lang = self.language.get()
        mic = self.mic.get()
        max_take = _spin_int(self.max_take, 0, 3600, 360)
        beam_val = _spin_int(self.beam, 1, 5, 2)
        cfg.update(keys)
        cfg.update({
            "model": self.model.get(),
            "inference_backend": self.inference_backend.get(),
            "compute_type": self.compute_type.get(),
            "max_vram_mb": _spin_int(self.max_vram_mb, 0, 65536, 0),
            "max_ram_mb": _spin_int(self.max_ram_mb, 0, 262144, 0),
            "model_idle_unload_seconds": _spin_int(self.idle_unload_s, 0, 3600, 0),
            "language": None if lang == "auto" else lang,
            "indic_script": ("roman" if self.script.get().startswith("roman")
                             else "native"),
            "input_device": None if mic == "System default" else mic,
            "insert_mode": self.insert_mode.get(),
            "overlay_position": self.overlay_pos.get(),
            "obsidian_vault": self.vault.get().strip(),
            "beam_size": beam_val,
            "max_take_seconds": max_take,
            "llm_backend": self.llm_backend.get(),
            "ollama_model": self.ollama_model.get().strip(),
            "ollama_url": clean_ol_url,
            "llm_model_path": self.llm_path.get().strip(),
            "dictionary": _text_to_pairs(self.dict_text.get("1.0", "end")),
            "snippets": _text_to_pairs(self.snippets.get("1.0", "end")),
            "vocabulary": [v.strip() for v in
                           self.vocab.get("1.0", "end").splitlines()
                           if v.strip()],
            "style_presets": {c: b.get() for c, b in self.presets.items()},
            "app_styles": app_styles,
        })
        for key, var in self.flags.items():
            cfg[key] = bool(var.get())

        self.app.save_config(cfg)
        # Apply heavy reloads off the tkinter main thread so the UI never freezes
        # waiting on an active transcription lock.
        threading.Thread(target=self.app.reload_config, daemon=True).start()
        self.win.destroy()


class HistoryWindow:
    def __init__(self, root, history_path, app=None):
        import history
        self.app = app
        self.win = tk.Toplevel(root)
        self.win.title("WhispLocal X History")
        self.win.attributes("-topmost", True)
        self.win.geometry("680x480")
        frame = ttk.Frame(self.win, padding=8)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Double-click to copy. Select a line and press "
                              "Correct to teach the app what you actually "
                              "said.").pack(anchor="w")
        self.all = history.load(history_path)
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=(6, 0))
        ttk.Label(bar, text="Search").pack(side="left")
        self.query = ttk.Entry(bar, width=30)
        self.query.pack(side="left", padx=(4, 10))
        self.query.bind("<KeyRelease>", lambda e: self._refresh())
        ttk.Label(bar, text="App").pack(side="left")
        self.app_filter = ttk.Combobox(
            bar, values=["All apps"] + history.apps(self.all),
            state="readonly", width=16)
        self.app_filter.set("All apps")
        self.app_filter.pack(side="left", padx=4)
        self.app_filter.bind("<<ComboboxSelected>>", lambda e: self._refresh())
        self.kind = ttk.Combobox(
            bar, values=["Everything", "Dictation", "Voice control",
                         "Edits"], state="readonly", width=12)
        self.kind.set("Everything")
        self.kind.pack(side="left", padx=4)
        self.kind.bind("<<ComboboxSelected>>", lambda e: self._refresh())
        self.listbox = tk.Listbox(frame, font=("Segoe UI", 10))
        self.listbox.pack(fill="both", expand=True, pady=6)
        self.entries = []
        self.listbox.bind("<Double-Button-1>", self._copy)
        bottom = ttk.Frame(frame)
        bottom.pack(fill="x")
        self.status = ttk.Label(bottom)
        self.status.pack(side="left")
        if app is not None:
            ttk.Button(bottom, text="Correct…", command=self._correct).pack(
                side="right")
        self._refresh()

    def _refresh(self):
        import history
        app = self.app_filter.get()
        task = {"Dictation": "transcribe", "Voice control": "command",
                "Edits": "edit"}.get(self.kind.get())
        self.entries = history.search(
            self.all, self.query.get(),
            app=None if app == "All apps" else app, task=task, limit=300)
        self.listbox.delete(0, "end")
        for e in self.entries:
            where = f"  · {e['app']}" if e.get("app") else ""
            self.listbox.insert(
                "end", f"[{e.get('ts', '?')}{where}]  {e.get('text', '')}")
        self.status.config(text=f"{len(self.entries)} of {len(self.all)} "
                                "entries")

    def _copy(self, _event):
        sel = self.listbox.curselection()
        if not sel:
            return
        import pyperclip
        pyperclip.copy(self.entries[sel[0]].get("text", ""))
        self.status.config(text="Copied to clipboard.")

    def _correct(self):
        sel = self.listbox.curselection()
        if not sel:
            self.status.config(text="Select a dictation first.")
            return
        entry = self.entries[sel[0]]
        original = entry.get("text", "")
        task = entry.get("task", "transcribe")
        # Command entries store "heard -> feedback"; the user wants to fix
        # the heard phrase, not the result note.
        if task == "command":
            from commands import heard_part
            original = heard_part(original)
        dlg = tk.Toplevel(self.win)
        dlg.title("Teach a correction")
        dlg.attributes("-topmost", True)
        f = ttk.Frame(dlg, padding=10)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="What the app heard:").pack(anchor="w")
        ttk.Label(f, text=original, wraplength=460,
                  foreground="#666").pack(anchor="w", pady=(0, 8))
        ttk.Label(f, text="What you actually said (edit below):").pack(
            anchor="w")
        box = tk.Text(f, width=60, height=4, font=("Segoe UI", 10),
                      wrap="word")
        box.pack(pady=(2, 8))
        box.insert("1.0", original)

        def save():
            corrected = box.get("1.0", "end").strip()
            n = self.app.teach_correction(original, corrected, task=task)
            if task == "command":
                self.status.config(
                    text=(f"Learned: {corrected} will now work." if n else
                          "No new phrase to learn."))
            else:
                self.status.config(
                    text=f"Learned {n} correction(s)." if n else
                    "No word-level changes found to learn.")
            dlg.destroy()

        btns = ttk.Frame(f)
        btns.pack(anchor="e")
        ttk.Button(btns, text="Learn", command=save).pack(side="left", padx=4)
        ttk.Button(btns, text="Cancel", command=dlg.destroy).pack(side="left")


class StatsWindow:
    """How much you dictate: words, speed, latency, time saved and streak."""

    def __init__(self, root, history_path, app=None):
        import history
        st = history.stats(history.load(history_path))
        self.win = tk.Toplevel(root)
        self.win.title("WhispLocal X Stats")
        self.win.attributes("-topmost", True)
        self.win.resizable(False, False)
        f = ttk.Frame(self.win, padding=16)
        f.pack()
        tiles = [
            (f"{st['total_words']:,}", "words dictated"),
            (f"{st['words_7d']:,}", "words in the last 7 days"),
            (f"{st['wpm']}", "words per minute when speaking"),
            (f"{st['minutes_saved']:,} min", "saved vs typing at 40 wpm"),
            (f"{st['avg_processing_s']:.2f} s", f"avg latency (RTF {st['avg_rtf']:.3f}x)"),
            (f"{st['dictations']} / {st['commands']} / {st['edits']} ({st['streak_days']}d)",
             "dictations / commands / edits (streak)"),
        ]
        for i, (value, caption) in enumerate(tiles):
            cell = ttk.Frame(f, padding=(10, 6))
            cell.grid(row=i // 2, column=i % 2, sticky="w")
            ttk.Label(cell, text=value, font=("Segoe UI", 18, "bold")).pack(
                anchor="w")
            ttk.Label(cell, text=caption, foreground="#666").pack(anchor="w")
        next_row = 3
        snap = app.status_snapshot() if app and hasattr(app, "status_snapshot") else None
        if snap:
            engine_line = (
                f"Engine: {snap.get('backend_label')} · {snap.get('model_name')}"
                + (f" · GPU: {snap.get('gpu_name')}" if snap.get("gpu_name") else "")
            )
            ttk.Label(f, text=engine_line, foreground="#2a7", wraplength=440).grid(
                row=next_row, column=0, columnspan=2, sticky="w", pady=(8, 0))
            next_row += 1
        if st["top_apps"]:
            apps = ", ".join(f"{a} ({n})" for a, n in st["top_apps"])
            ttk.Label(f, text=f"Most dictated into: {apps}",
                      wraplength=420).grid(row=next_row, column=0, columnspan=2,
                                           sticky="w", pady=(10, 0))
            next_row += 1
        ttk.Label(f, text="Computed from your local history file. Nothing "
                          "leaves this computer.", foreground="#888").grid(
            row=next_row, column=0, columnspan=2, sticky="w", pady=(6, 0))
