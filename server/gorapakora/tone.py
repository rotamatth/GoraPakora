"""Punjabi tone analysis — the core measurement of the app.

Punjabi is the only major Indo-Aryan language with lexical tone. The letters
romanised gh/jh/dh/ḍh/bh largely stopped being breathy-voiced stops; what
survives of them is a pitch contour on the neighbouring vowel:

    ਕੋੜਾ  koṛaa   whip      level tone
    ਘੋੜਾ  kòṛaa   horse     low tone   — pitch dips then rises, and there is no /g/
    ਕੋਹੜਾ kóṛaa   leprosy   high tone  — pitch falls

An English speaker who reads "ghoṛā" and produces a hard /g/ sounds foreign no
matter how good their grammar is. So tone is what we measure first.

Two things make this tractable:

  1. Tone lives in f0, which Praat tracks reliably and cheaply.
  2. Tone is a *shape*, so comparing a male learner against a female native
     speaker works fine once both are expressed in semitones relative to their
     own median pitch. Absolute Hz would be meaningless across sexes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import parselmouth
from librosa.sequence import dtw

from .audio import Clip

# Contours are resampled to this many points before comparison. Enough to
# resolve a dip-then-rise; few enough that DTW stays microseconds.
CONTOUR_POINTS = 48

# Gaps shorter than this (unvoiced stops mid-word) get interpolated across.
# Longer gaps are real boundaries and split the contour.
MAX_INTERP_GAP_S = 0.06

# DTW distance in semitones at which the score reaches ~37/100.
SCORE_DECAY_SEMITONES = 3.0


class Tone(StrEnum):
    LEVEL = "level"
    LOW = "low"
    HIGH = "high"


@dataclass(frozen=True)
class Contour:
    """A pitch contour in semitones relative to the speaker's own median."""

    values: np.ndarray  # shape (CONTOUR_POINTS,)
    voiced_fraction: float
    median_hz: float

    @property
    def range_st(self) -> float:
        return float(self.values.max() - self.values.min())


@dataclass(frozen=True)
class ToneResult:
    score: int  # 0-100 against the reference contour
    detected: Tone
    expected: Tone
    confidence: float  # 0-1, margin between best and runner-up template
    learner: Contour
    reference: Contour | None
    note: str

    @property
    def correct(self) -> bool:
        return self.detected is self.expected


def extract_f0(
    clip: Clip,
    floor_hz: float = 60.0,
    ceiling_hz: float = 500.0,
    time_step: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (times, f0_hz) with 0.0 at unvoiced frames.

    The default 60-500Hz window spans both a low male and a high female voice.
    Once a speaker has a calibration profile, pass a window tightened around
    their median — Praat halves its octave-error rate on a narrow window, and
    an octave error looks exactly like a tone error.
    """
    sound = parselmouth.Sound(clip.samples.astype(np.float64), sampling_frequency=clip.sr)
    pitch = sound.to_pitch(time_step=time_step, pitch_floor=floor_hz, pitch_ceiling=ceiling_hz)
    return pitch.xs(), pitch.selected_array["frequency"]


def _interpolate_short_gaps(f0: np.ndarray, time_step: float) -> np.ndarray:
    """Bridge unvoiced stretches that sit inside a single syllable.

    ਘੋੜਾ has a voiceless retroflex flap in the middle. Praat reports 0 there,
    but the tone continues across it — treating that as a contour boundary
    would cut the word's single contour into two meaningless halves.
    """
    out = f0.copy()
    voiced = out > 0
    if not voiced.any():
        return out

    max_gap = int(MAX_INTERP_GAP_S / time_step)
    idx = np.flatnonzero(voiced)
    first, last = idx[0], idx[-1]

    gap_start = None
    for i in range(first, last + 1):
        if voiced[i]:
            if gap_start is not None and (i - gap_start) <= max_gap:
                out[gap_start:i] = np.linspace(
                    out[gap_start - 1], out[i], i - gap_start + 2
                )[1:-1]
            gap_start = None
        elif gap_start is None:
            gap_start = i

    return out


def to_contour(
    clip: Clip,
    speaker_median_hz: float | None = None,
    floor_hz: float = 60.0,
    ceiling_hz: float = 500.0,
) -> Contour:
    """Turn audio into a normalised, fixed-length pitch contour.

    `speaker_median_hz` should come from the speaker's calibration recordings.
    Falling back to the clip's own median is fine for shape comparison but loses
    where the contour sits in the speaker's range — so calibrate when you can.
    """
    time_step = 0.01
    _, f0 = extract_f0(clip, floor_hz, ceiling_hz, time_step)
    f0 = _interpolate_short_gaps(f0, time_step)

    voiced = f0 > 0
    voiced_fraction = float(voiced.mean()) if len(f0) else 0.0
    if voiced.sum() < 3:
        return Contour(np.zeros(CONTOUR_POINTS), voiced_fraction, 0.0)

    idx = np.flatnonzero(voiced)
    segment = f0[idx[0] : idx[-1] + 1]
    segment = segment[segment > 0]

    median = speaker_median_hz or float(np.median(segment))
    semitones = 12.0 * np.log2(segment / median)

    resampled = np.interp(
        np.linspace(0.0, 1.0, CONTOUR_POINTS),
        np.linspace(0.0, 1.0, len(semitones)),
        semitones,
    )
    return Contour(resampled, voiced_fraction, median)


def distance(a: Contour, b: Contour) -> float:
    """Mean per-step DTW distance in semitones.

    DTW rather than pointwise distance because a learner speaking slower than
    the reference should not be penalised for timing — only for pitch shape.
    Timing is measured separately, in timing.py.
    """
    cost, path = dtw(
        X=a.values.reshape(1, -1),
        Y=b.values.reshape(1, -1),
        metric="euclidean",
        subseq=False,
    )
    return float(cost[-1, -1] / len(path))


def score_against(learner: Contour, reference: Contour) -> int:
    d = distance(learner, reference)
    return int(round(100.0 * np.exp(-d / SCORE_DECAY_SEMITONES)))


# --- Classification ----------------------------------------------------------
#
# Two paths. Template matching is the real one: it compares against contours
# averaged from the native speaker's own recordings, so it learns her Majhi
# rather than a textbook idealisation. The shape heuristic exists so the app is
# testable before those recordings land.


def classify_by_template(
    contour: Contour, templates: dict[Tone, Contour]
) -> tuple[Tone, float]:
    ranked = sorted(
        ((distance(contour, ref), tone) for tone, ref in templates.items()),
        key=lambda pair: pair[0],
    )
    best_d, best_tone = ranked[0]
    runner_up_d = ranked[1][0] if len(ranked) > 1 else best_d + 1.0

    # Confidence is the relative margin: a contour sitting equidistant between
    # two templates is a coin flip and should be reported as one.
    confidence = float(np.clip((runner_up_d - best_d) / max(runner_up_d, 1e-6), 0.0, 1.0))
    return best_tone, confidence


def classify_by_shape(contour: Contour) -> tuple[Tone, float]:
    """Heuristic fallback: read the contour's gross shape.

    low  — fall-rise, or a plain rise from a low start
    high — starts high and falls
    level — stays within a narrow band

    Endpoint difference alone cannot separate these. A fall-rise that begins
    high ends with almost no net change and reads as level, which is how a
    textbook ਘੋੜਾ gets scored as correct when it was said flat. Low tone is
    therefore detected from the depth of its trough relative to both ends, with
    net rise as a second route for contours that just rise.

    Kept deliberately in step with `classify()` in client/dist/js/pitch.js —
    the two run the same decision on the same contour, and a learner should
    never see the offline verdict disagree with the server's.
    """
    v = contour.values
    if contour.range_st < 1.5:
        return Tone.LEVEL, 0.6

    n = len(v)
    third = n // 3
    head, tail = float(v[:third].mean()), float(v[-third:].mean())
    trough_value = float(v.min())
    trough_at = int(np.argmin(v)) / n
    net = tail - head

    # How far the contour sags below its own endpoints.
    dip = min(head, tail) - trough_value
    dips = dip > 1.2 and 0.15 < trough_at < 0.85

    if dips or net > 1.0:
        return Tone.LOW, min(1.0, max(dip, net) / 4.0)
    if net < -1.0:
        return Tone.HIGH, min(1.0, -net / 4.0)
    return Tone.LEVEL, 0.5


_NOTES = {
    (Tone.LOW, Tone.LEVEL): (
        "Flat where it should dip. {word} is a low-tone word — let your pitch fall "
        "on the first vowel and come back up. And remember there is no 'g' sound."
    ),
    (Tone.LOW, Tone.HIGH): (
        "You fell where you should dip and rise. {word} goes down then back up."
    ),
    (Tone.HIGH, Tone.LEVEL): (
        "Flat where it should fall. {word} starts high and drops away."
    ),
    (Tone.HIGH, Tone.LOW): (
        "Inverted — you rose at the end. {word} falls and stays down."
    ),
    (Tone.LEVEL, Tone.LOW): (
        "You added a dip that isn't there. {word} is flat — steady pitch throughout."
    ),
    (Tone.LEVEL, Tone.HIGH): (
        "You added a fall that isn't there. {word} is flat — steady pitch throughout."
    ),
}


def analyse(
    clip: Clip,
    expected: Tone,
    word: str,
    reference: Contour | None = None,
    templates: dict[Tone, Contour] | None = None,
    speaker_median_hz: float | None = None,
) -> ToneResult:
    learner = to_contour(clip, speaker_median_hz)

    if templates:
        detected, confidence = classify_by_template(learner, templates)
    else:
        detected, confidence = classify_by_shape(learner)

    score = score_against(learner, reference) if reference else (
        100 if detected is expected else 40
    )

    if detected is expected:
        note = (
            f"Tone is right on {word}."
            if score >= 80
            else f"Right tone on {word}, but the shape is loose — listen and go again."
        )
    else:
        note = _NOTES.get((expected, detected), "Tone doesn't match.").format(word=word)

    return ToneResult(
        score=score,
        detected=detected,
        expected=expected,
        confidence=confidence,
        learner=learner,
        reference=reference,
        note=note,
    )


def build_templates(examples: dict[Tone, list[Contour]]) -> dict[Tone, Contour]:
    """Average the native speaker's clips per tone class into one template each.

    Called once after her recordings are split. Three takes of sixty tone words
    gives roughly sixty contours per class — plenty for a stable mean.
    """
    templates: dict[Tone, Contour] = {}
    for tone, contours in examples.items():
        if not contours:
            continue
        stacked = np.vstack([c.values for c in contours])
        templates[tone] = Contour(
            values=stacked.mean(axis=0),
            voiced_fraction=float(np.mean([c.voiced_fraction for c in contours])),
            median_hz=float(np.median([c.median_hz for c in contours])),
        )
    return templates
