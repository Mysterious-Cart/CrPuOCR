"""Script-dispatch tokenization for Khmer OCR (vendored from Netra-OCR)."""

from .base import ScriptSegmenter, detect_script, register_segmenter
from .dispatch import CharSegmenter, MultiScriptSegmenter
from .khmer_kcc import KCCSegmenter, segment_kcc

__all__ = [
    "ScriptSegmenter",
    "detect_script",
    "register_segmenter",
    "CharSegmenter",
    "MultiScriptSegmenter",
    "KCCSegmenter",
    "segment_kcc",
]
