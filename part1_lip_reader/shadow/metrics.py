"""Evaluation metrics & word-level confusion alignment for Shadow-Mode Lip Reading.

Computes:
  - Word Error Rate (WER) & Word Accuracy (1 - WER, clamped to [0, 1])
  - Character Error Rate (CER) & Character Accuracy (smooth early progress signal)
  - Word-level substitution pairs [(predicted_word, truth_word), ...] via Levenshtein backtrace
    so homophene mistakes (e.g. 'knees' -> 'keys', 'bandage' -> 'package') automatically
    populate the user's Personal Confusion Memory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

_PUNCT_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for fair WER/CER scoring."""
    cleaned = _PUNCT_RE.sub(" ", (text or "").lower())
    return _WS_RE.sub(" ", cleaned).strip()


@dataclass
class AlignmentMetrics:
    """Detailed word & character accuracy plus extracted substitution confusions."""

    reference: str
    hypothesis: str
    wer: float
    word_accuracy: float
    cer: float
    char_accuracy: float
    ref_words: int
    substitutions: int
    deletions: int
    insertions: int
    confusion_pairs: List[Tuple[str, str]] = field(default_factory=list)


def _levenshtein_backtrace(ref: List[str], hyp: List[str]) -> Tuple[int, int, int, List[Tuple[str, str]]]:
    """Return (substitutions, deletions, insertions, [(hyp_word, ref_word), ...])."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, ops_tag) where ops_tag in {'M', 'S', 'D', 'I'}
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "I"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "M"
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                if best == sub:
                    back[i][j] = "S"
                elif best == dele:
                    back[i][j] = "D"
                else:
                    back[i][j] = "I"

    subs = dels = ins = 0
    confusions: List[Tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "M":
            i -= 1
            j -= 1
        elif op == "S":
            subs += 1
            confusions.append((hyp[j - 1], ref[i - 1]))
            i -= 1
            j -= 1
        elif op == "D":
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    confusions.reverse()
    return subs, dels, ins, confusions


def compute_alignment_metrics(reference: str, hypothesis: str) -> AlignmentMetrics:
    """Compute WER, Word Accuracy, CER, Char Accuracy, and word substitution pairs."""
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    ref_words = ref_norm.split() if ref_norm else []
    hyp_words = hyp_norm.split() if hyp_norm else []

    if not ref_words:
        wer = 0.0 if not hyp_words else 1.0
        subs, dels, ins, confusions = 0, 0, len(hyp_words), []
    else:
        subs, dels, ins, confusions = _levenshtein_backtrace(ref_words, hyp_words)
        wer = (subs + dels + ins) / len(ref_words)

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    if not ref_chars:
        cer = 0.0 if not hyp_chars else 1.0
    else:
        c_subs, c_dels, c_ins, _ = _levenshtein_backtrace(ref_chars, hyp_chars)
        cer = (c_subs + c_dels + c_ins) / len(ref_chars)

    return AlignmentMetrics(
        reference=ref_norm,
        hypothesis=hyp_norm,
        wer=round(wer, 4),
        word_accuracy=round(max(0.0, 1.0 - wer), 4),
        cer=round(cer, 4),
        char_accuracy=round(max(0.0, 1.0 - cer), 4),
        ref_words=len(ref_words),
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        confusion_pairs=confusions,
    )
