"""Khmer Character Cluster (KCC) segmentation (vendored from Netra-OCR).

KCC is the orthographic syllable unit (e.g. សាលាក្តី = សា+លា+ក្តី, 3 KCCs).

Rule: scan left to right accumulating characters. Start a new cluster right
before a character that starts a KCC (consonant, independent vowel, symbol,
digit, lunar-date char) -- unless the current character is COENG (U+17D2),
which always glues to the subscript consonant that follows.
"""

import re

_CONSONANTS = "កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវឝឞសហឡ"
_INDEPENDENT_VOWELS = "អឣឤឥឦឧឨឩឪឫឬឭឮឯឰឱឲឳ"
_KHCONST = set(_CONSONANTS + _INDEPENDENT_VOWELS)

_KHVOWEL = set("ាិីឹឺុូួើឿៀេែៃោៅំះៈ")

_KHSUB = "្"

_KHDIAC = set("៉៊់៌៍៎៏័៑៝")

_KHSYM = set("។៕៖ៗ៘៙៚ ")
_KHNUMBER = set("០១២៣៤៥៦៧៨៩")
_KHLUNAR = set(chr(cp) for cp in range(0x19E0, 0x1A00))

_KHMER_BLOCK = re.compile("[ក-៿]")


def _is_khmer_char(ch: str) -> bool:
    return bool(_KHMER_BLOCK.match(ch)) or ch in _KHSYM or ch in _KHLUNAR


def _is_start_of_kcc(ch: str) -> bool:
    if _is_khmer_char(ch):
        return ch in _KHCONST or ch in _KHSYM or ch in _KHNUMBER or ch in _KHLUNAR
    return True


def segment_kcc(text: str) -> list[str]:
    """Segment a run of Khmer text into Khmer Character Clusters."""
    segs: list[str] = []
    cur = ""
    for i, c in enumerate(text):
        cur += c
        nextchar = text[i + 1] if i + 1 < len(text) else ""
        if nextchar == "" or _is_start_of_kcc(nextchar) and c != _KHSUB:
            segs.append(cur)
            cur = ""
    if cur:
        segs.append(cur)
    return segs


class KCCSegmenter:
    def segment(self, text: str) -> list[str]:
        return segment_kcc(text)
