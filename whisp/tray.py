"""System tray icon and menu. Runs in its own thread; anything that
touches tkinter is routed to the UI thread through app.ui()."""
from functools import partial

import pystray
from PIL import Image, ImageDraw

from settings import MODELS

LANGUAGE_CHOICES = [
    ("Auto-detect", None),
    ("English", "en"),
    ("Tamil", "ta"),
    ("Hindi", "hi"),
    ("Spanish", "es"),
    ("French", "fr"),
    ("German", "de"),
]


def make_icon(size=64):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = size / 64.0
    d.rounded_rectangle([24 * s, 8 * s, 40 * s, 36 * s], radius=8 * s, fill="#8be9fd")
    d.arc([16 * s, 20 * s, 48 * s, 48 * s], start=0, end=180,
          fill="#8be9fd", width=max(2, int(4 * s)))
    d.line([32 * s, 48 * s, 32 * s, 56 * s], fill="#8be9fd", width=max(2, int(4 * s)))
    d.line([22 * s, 56 * s, 42 * s, 56 * s], fill="#8be9fd", width=max(2, int(4 * s)))
    return img


def _status_summary(app, kind):
    snap_fn = getattr(app, "status_snapshot", None)
    if callable(snap_fn):
        snap = snap_fn()
        if kind == "backend":
            return f"Engine: {snap.get('backend_label', 'auto')} · {snap.get('model_name', 'base')}"
        mic = snap.get("mic_name") or "System default"
        if len(mic) > 36:
            mic = mic[:33] + "…"
        fb = " (fallback)" if snap.get("mic_using_fallback") else ""
        return f"Mic: {mic}{fb}"
    if kind == "backend":
        return f"Model: {app.transcriber.model_name}"
    return f"Mic: {app.recorder.device or 'System default'}"


def _unload_models(app):
    res = getattr(app, "resources", None)
    if res is not None:
        res.unload_all(reason="tray")


def build_tray(app):
    model_items = [
        pystray.MenuItem(
            m,
            partial(lambda name, *a: app.set_model(name), m),
            radio=True,
            checked=partial(lambda name, item: app.config.get("model") == name, m),
        )
        for m in MODELS
    ]
    lang_items = [
        pystray.MenuItem(
            label,
            partial(lambda code, *a: app.set_language(code), code),
            radio=True,
            checked=partial(
                lambda code, item: app.config.get("language") == code, code),
        )
        for label, code in LANGUAGE_CHOICES
    ] + [pystray.MenuItem("More in Settings…", None, enabled=False)]
    mode_items = [
        pystray.MenuItem(
            "Dictation (speech to text)",
            lambda *a: app.set_mode("dictate"),
            radio=True,
            checked=lambda item: app.config.get("mode", "dictate") != "command"),
        pystray.MenuItem(
            "Voice control (open apps, commands)",
            lambda *a: app.set_mode("command"),
            radio=True,
            checked=lambda item: app.config.get("mode") == "command"),
    ]
    menu = pystray.Menu(
        pystray.MenuItem(lambda item: f"WhispLocal X {app.version} — hotkey: {app.hotkey}",
                         None, enabled=False),
        pystray.MenuItem(lambda item: _status_summary(app, "backend"),
                         None, enabled=False),
        pystray.MenuItem(lambda item: _status_summary(app, "mic"),
                         None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Mode", pystray.Menu(*mode_items)),
        pystray.MenuItem("Settings…", lambda *a: app.open_settings()),
        pystray.MenuItem("History…", lambda *a: app.open_history()),
        pystray.MenuItem("Stats…", lambda *a: app.open_stats()),
        pystray.MenuItem("Model", pystray.Menu(*model_items)),
        pystray.MenuItem("Language", pystray.Menu(*lang_items)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Paste last dictation", lambda *a: app.paste_last()),
        pystray.MenuItem("Retry last recording", lambda *a: app.retry_last()),
        pystray.MenuItem("Unload models (free VRAM)", lambda *a: _unload_models(app)),
        pystray.MenuItem("Incognito (save nothing)",
                         lambda *a: app.toggle_incognito(),
                         checked=lambda item: app.incognito),
        pystray.MenuItem("Pause dictation", lambda *a: app.toggle_pause(),
                         checked=lambda item: app.paused),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", lambda *a: app.quit()),
    )
    return pystray.Icon("WhispLocal X", make_icon(),
                        "WhispLocal X — offline GPU dictation", menu)
