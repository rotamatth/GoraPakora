"""Gemination and vowel length — the durational contrasts.

Punjabi distinguishes words purely by how long a consonant is held:

    ਪਕਾ  pakaa   cook        ਪੱਕਾ pakkaa  firm/ripe
    ਪਤਾ  pataa   address     ਪੱਤਾ pattaa  leaf
    ਦਸ   das     ten         ਦੱਸ  dass    tell

English has nothing like this within a word, so learners systematically
under-hold geminates and the distinction collapses. A geminate stop runs about
twice the closure duration of its singleton.

Absolute durations don't transfer between speakers — people talk at different
speeds — so everything here is a *ratio* of the held consonant to the whole
word. That ratio is stable across speaking rate, which is what makes it
comparable between a fast native speaker and a slow learner.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .audio import Clip

# Closure ratio below/above which we call singleton vs geminate, when no native
# reference is available. Derived from the ~2x duration relationship.
SINGLETON_MAX_RATIO = 0.16
GEMINATE_MIN_RATIO = 0.26


@dataclass(frozen=True)
class TimingResult:
    closure_ratio: float | None
    closure_ms: float | None
    held_long_enough: bool | None
    expected_geminate: bool
    score: int
    note: str

    @property
    def correct(self) -> bool:
        return self.held_long_enough is self.expected_geminate


def _longest_internal_quiet(clip: Clip) -> tuple[int, int] | None:
    """Find the longest low-energy stretch that isn't leading/trailing silence.

    For a stop geminate that stretch is the closure — the silent hold before the
    release. For ਪੱਕਾ it's the held /k/; for ਪਕਾ it's brief or absent.
    """
    hop = 64
    rms = librosa.feature.rms(y=clip.samples, frame_length=256, hop_length=hop)[0]
    if rms.size < 5:
        return None

    quiet = rms < (0.18 * rms.max())

    # Ignore silence at the edges: only gaps bracketed by sound are closures.
    loud = np.flatnonzero(~quiet)
    if loud.size < 2:
        return None
    first, last = loud[0], loud[-1]

    best: tuple[int, int] | None = None
    best_len = 0
    run_start = None

    for i in range(first, last + 1):
        if quiet[i]:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and (i - run_start) > best_len:
                best_len = i - run_start
                best = (run_start, i)
            run_start = None

    if best is None:
        return None
    return best[0] * hop, best[1] * hop


def measure(clip: Clip) -> tuple[float, float] | None:
    """Return (closure_ratio, closure_ms), or None if no closure is findable."""
    trimmed = clip.trimmed()
    if trimmed.duration <= 0:
        return None

    span = _longest_internal_quiet(trimmed)
    if span is None:
        return 0.0, 0.0

    closure_samples = span[1] - span[0]
    closure_ms = 1000.0 * closure_samples / trimmed.sr
    return closure_samples / len(trimmed.samples), closure_ms


def analyse(
    clip: Clip,
    expected_geminate: bool,
    word: str,
    reference_ratio: float | None = None,
) -> TimingResult:
    measured = measure(clip)
    if measured is None:
        return TimingResult(
            None, None, None, expected_geminate, 0,
            "Couldn't measure the consonant hold — record again.",
        )

    ratio, closure_ms = measured

    if reference_ratio is not None:
        # Judge against her actual production of this exact word. Halfway
        # between her ratio and the opposite category is the decision point.
        opposite = SINGLETON_MAX_RATIO if expected_geminate else GEMINATE_MIN_RATIO
        midpoint = (reference_ratio + opposite) / 2.0
        held_long = ratio > midpoint if expected_geminate else ratio < midpoint
        closeness = 1.0 - min(1.0, abs(ratio - reference_ratio) / max(reference_ratio, 0.08))
        score = int(round(100 * closeness)) if held_long else int(round(30 * closeness))
    else:
        held_long = ratio >= GEMINATE_MIN_RATIO if expected_geminate else ratio <= SINGLETON_MAX_RATIO
        score = 85 if held_long else 30

    if held_long:
        note = f"Consonant length is right on {word} ({closure_ms:.0f}ms hold)."
    elif expected_geminate:
        note = (
            f"Too short on {word} — you held it {closure_ms:.0f}ms. Double consonants "
            f"get roughly twice the hold. Stop the airflow completely and wait a beat "
            f"before releasing."
        )
    else:
        note = (
            f"Too long on {word} — {closure_ms:.0f}ms. This one is a single consonant; "
            f"holding it turns it into a different word."
        )

    return TimingResult(ratio, closure_ms, held_long, expected_geminate, score, note)
