"""Post-transcription text cleanup: filler removal, custom dictionary,
spacing and capitalization fixes.
"""
import re

FILLERS = [
    "um", "umm", "ummm", "uh", "uhh", "uhm", "er", "erm", "ah", "ahh",
    "hmm", "hm", "mmm", "mm-hmm", "mhm",
]
_WORD = r"[\w'\u0900-\u0DFF\u0600-\u06FF]"
_FILLER_RE = re.compile(
    rf"(?<!{_WORD})(" + "|".join(re.escape(f) for f in FILLERS) + rf")(?!{_WORD})[,.]?\s*",
    re.IGNORECASE,
)


def clean(text, config):
    """Clean up raw transcription text and return the polished string.

    Applies, gated by ``config`` flags: filler-word removal
    (``remove_fillers``, default on), custom find/replace via ``dictionary``,
    whitespace/punctuation-spacing normalization (always), first-letter and
    sentence-start capitalization (``capitalize_first``, default on), and
    optional trailing-period stripping (``strip_trailing_period``). Empty
    input is returned unchanged.
    """
    if not text:
        return text

    if config.get("remove_fillers", True):
        text = _FILLER_RE.sub("", text)

    for wrong, right in (config.get("dictionary") or {}).items():
        text = re.sub(
            rf"(?<!{_WORD})" + re.escape(wrong) + rf"(?!{_WORD})",
            right,
            text,
            flags=re.IGNORECASE,
        )

    # Normalize whitespace and punctuation spacing left behind by removals.
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:!?])(?=[^\s\d])", r"\1 ", text)
    # Space after missing-space sentence periods (e.g. "done.Next") without
    # breaking abbreviations ("e.g."), filenames ("app.py"), or domains ("github.com").
    text = re.sub(r"(?<!\b\w)\.(?=[A-Z\u0900-\u0DFF])", ". ", text)
    text = re.sub(r"([,.!?]){2,}", r"\1", text)
    text = text.lstrip(",.;: ")

    if text and config.get("capitalize_first", True):
        text = text[0].upper() + text[1:]
        # Re-capitalize sentence starts left lowercase by filler removal.
        text = re.sub(
            r"(?<!\be\.g)(?<!\bi\.e)([.!?]\s+)([a-z])",
            lambda m: m.group(1) + m.group(2).upper(),
            text,
        )
        # Standalone English pronoun "i" / "i'm" / "i've" / "i'll" / "i'd"
        text = re.sub(
            r"(?<![\w.\-/])i(?=(?:'(?:m|ve|ll|d))?(?![\w.]))",
            "I",
            text,
        )

    if config.get("strip_trailing_period", False) and text.endswith("."):
        text = text[:-1]

    return text
