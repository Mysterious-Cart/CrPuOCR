"""Script-dispatch tokenization interfaces (vendored from Netra-OCR)."""

from typing import Protocol


class ScriptSegmenter(Protocol):
    def segment(self, text: str) -> list[str]:
        ...


KHMER_RANGE = (0x1780, 0x17FF)


def detect_script(ch: str) -> str:
    """Classify a single character into a script tag used for dispatch."""
    cp = ord(ch)
    if KHMER_RANGE[0] <= cp <= KHMER_RANGE[1]:
        return "khmer"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if ch.isascii() and ch.isdigit():
        return "digit"
    return "other"


SCRIPT_SEGMENTERS: dict[str, ScriptSegmenter] = {}


def register_segmenter(script: str, segmenter: ScriptSegmenter) -> None:
    SCRIPT_SEGMENTERS[script] = segmenter
