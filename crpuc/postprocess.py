"""Output post-processing. Vendored verbatim from Netra-OCR
(``training/netra_ocr_train/postprocess.py``) so decoded strings are cleaned
identically and CER stays comparable between projects.
"""

import re

# Unicode replacement char (U+FFFD) + other control junk. Latin letters and
# digits are intentionally KEPT because the vocab uses them for legitimate
# mixed Khmer text.
_NOISE_CHARS = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")

# A multi-character cluster (2-20 chars, no spaces) immediately repeated 2+
# times within a single word, e.g. "រាំរាំ" -> "រាំ".
_REPEAT_CLUSTER = re.compile(r"(\S{2,20}?)\1{1,}")

# The same whitespace-separated token repeated consecutively.
_REPEAT_TOKEN = re.compile(r"(\S+)(?:\s+\1)+")

# MRZ (machine-readable zone) chars are only A-Z, 0-9 and the '<' filler.
_MRZ_CHARS = re.compile(r"[A-Z0-9<]")


def _is_mrz_line(text: str) -> bool:
    stripped = text.replace(" ", "")
    if len(stripped) < 10 or "<<" not in stripped:
        return False
    return len(_MRZ_CHARS.findall(stripped)) / len(stripped) >= 0.85


def clean_text(text: str, max_repeat: int = 3) -> str:
    """Collapse decoder-loop garbage: noise chars, runaway repeats, dup tokens."""
    text = _NOISE_CHARS.sub("", text)
    if _is_mrz_line(text):
        return re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"(.)\1{" + str(max_repeat) + r",}", r"\1", text)
    for _ in range(3):
        collapsed = _REPEAT_CLUSTER.sub(r"\1", text)
        if collapsed == text:
            break
        text = collapsed
    text = _REPEAT_TOKEN.sub(r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text
