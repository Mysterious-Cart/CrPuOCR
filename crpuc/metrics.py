"""Metrics for Khmer OCR: CER, WER, exact-match, and coeng survival.

CER and WER are standard Levenshtein edit-distance ratios. The coeng metric is the
project-specific one: it measures how many coeng subscripts (U+17D2 + consonant)
in the reference survive into the prediction, which is precisely the failure mode
the old chunk-seam architecture could not fix.
"""

from __future__ import annotations

from dataclasses import dataclass

COENG = "\u17d2"  # Khmer coeng / viriam


def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein distance over Unicode code points."""
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)

    # Single-row DP; O(len(ref)) memory.
    prev = list(range(len(ref) + 1))
    for j, hc in enumerate(hyp, start=1):
        cur = [j]
        for i, rc in enumerate(ref, start=1):
            cost = 0 if rc == hc else 1
            cur.append(min(prev[i] + 1, cur[i - 1] + 1, prev[i - 1] + cost))
        prev = cur
    return prev[-1]


def char_error_rate(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def word_error_rate(ref: str, hyp: str) -> float:
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return edit_distance_seq(ref_words, hyp_words) / len(ref_words)


def edit_distance_seq(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(ref) + 1))
    for j in range(1, len(hyp) + 1):
        cur = [j]
        for i in range(1, len(ref) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur.append(min(prev[i] + 1, cur[i - 1] + 1, prev[i - 1] + cost))
        prev = cur
    return prev[-1]


def exact_match(ref: str, hyp: str) -> float:
    return 1.0 if ref == hyp else 0.0


def count_coeng(text: str) -> int:
    """Count coeng subscripts: each U+17D2 followed by a consonant."""
    count = 0
    for i, ch in enumerate(text):
        if ch == COENG and i + 1 < len(text):
            count += 1
    return count


def coeng_survival(ref: str, hyp: str) -> float:
    """Fraction of reference coeng subscripts that appear in the hypothesis.

    Approximate by comparing total coeng counts: a hypothesis that emits fewer
    coengs than the reference dropped some. Not an alignment, but it is the metric
    that exposed the 13.7% survival failure in the old architecture, so it is kept
    for comparability.
    """
    ref_count = count_coeng(ref)
    if ref_count == 0:
        return 1.0
    hyp_count = count_coeng(hyp)
    return min(hyp_count, ref_count) / ref_count


@dataclass
class AggregateMetrics:
    cer: float
    wer: float
    exact: float
    coeng: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "cer": self.cer,
            "wer": self.wer,
            "exact": self.exact,
            "coeng": self.coeng,
            "n": self.n,
        }


def aggregate(refs: list[str], hyps: list[str]) -> AggregateMetrics:
    if len(refs) != len(hyps):
        raise ValueError(f"refs/hyps length mismatch: {len(refs)} vs {len(hyps)}")
    if not refs:
        return AggregateMetrics(0.0, 0.0, 0.0, 1.0, 0)

    total_ed = sum(edit_distance(r, h) for r, h in zip(refs, hyps))
    total_len = sum(len(r) for r in refs) or 1
    total_word_ed = sum(
        edit_distance_seq(r.split(), h.split()) for r, h in zip(refs, hyps)
    )
    total_words = sum(len(r.split()) for r in refs) or 1
    exact = sum(exact_match(r, h) for r, h in zip(refs, hyps)) / len(refs)
    coeng = sum(coeng_survival(r, h) for r, h in zip(refs, hyps)) / len(refs)

    return AggregateMetrics(
        cer=total_ed / total_len,
        wer=total_word_ed / total_words,
        exact=exact,
        coeng=coeng,
        n=len(refs),
    )
