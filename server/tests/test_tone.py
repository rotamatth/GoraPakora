"""Tone engine tests using synthesised contours.

We can't test against real Punjabi until the native recordings arrive, but we
can verify the machinery: that a known pitch shape goes in and the matching
Tone comes out. If a synthetic fall isn't classified HIGH, nothing downstream
can work.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gorapakora.audio import Clip
from gorapakora.tone import (
    Tone,
    build_templates,
    classify_by_shape,
    classify_by_template,
    distance,
    score_against,
    to_contour,
)

SR = 16_000


def synth(shape: np.ndarray, base_hz: float = 120.0, duration: float = 0.5) -> Clip:
    """Build a voiced signal whose f0 follows `shape` (in semitones).

    Several harmonics with falling amplitude, because Praat's autocorrelation
    tracker needs a genuinely periodic signal — a pure sine is tracked poorly.
    """
    n = int(SR * duration)
    f0 = base_hz * 2.0 ** (np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(shape)), shape) / 12.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / SR

    sig = np.zeros(n, dtype=np.float64)
    for harmonic in range(1, 12):
        sig += np.sin(phase * harmonic) / harmonic

    envelope = np.minimum(1.0, np.linspace(0, 8, n)) * np.minimum(1.0, np.linspace(8, 0, n))
    sig = sig * envelope / np.abs(sig).max()
    return Clip(sig.astype(np.float32), SR)


LEVEL = np.zeros(20)
FALL = np.linspace(3.0, -3.0, 20)                      # high tone
DIP_RISE = np.concatenate([np.linspace(0, -4, 10), np.linspace(-4, 3, 10)])  # low tone
RISE = np.linspace(-3.0, 3.0, 20)                      # low tone, no trough

# A fall-rise that begins above its own mean. Net endpoint change is under a
# semitone, so any classifier keying on start-vs-end reads it as level — which
# is exactly how a flat ਘੋੜਾ used to score as correct.
DIP_FROM_HIGH = np.concatenate([np.linspace(2.0, -3.0, 10), np.linspace(-3.0, 2.6, 10)])


def test_contour_extraction_captures_direction():
    level = to_contour(synth(LEVEL))
    fall = to_contour(synth(FALL))

    assert level.voiced_fraction > 0.5, "synthetic vowel should track as voiced"
    assert level.range_st < 1.5, f"flat f0 gave {level.range_st:.2f}st of range"
    assert fall.values[:8].mean() > fall.values[-8:].mean(), "falling contour did not fall"


def test_shape_heuristic_separates_the_three_tones():
    assert classify_by_shape(to_contour(synth(LEVEL)))[0] is Tone.LEVEL
    assert classify_by_shape(to_contour(synth(FALL)))[0] is Tone.HIGH
    assert classify_by_shape(to_contour(synth(DIP_RISE)))[0] is Tone.LOW
    assert classify_by_shape(to_contour(synth(RISE)))[0] is Tone.LOW


def test_fall_rise_starting_high_is_not_read_as_level():
    """Regression: net endpoint change is near zero here, but the trough is real.

    Scoring this as level would tell a learner their flat ਘੋੜਾ was correct —
    the single worst failure this app could have.
    """
    contour = to_contour(synth(DIP_FROM_HIGH))
    tone, _ = classify_by_shape(contour)
    assert tone is Tone.LOW, f"fall-rise classified as {tone}"


@pytest.mark.parametrize("base_hz", [95.0, 130.0, 210.0])
def test_classification_is_stable_across_voice_pitch(base_hz):
    for shape, expected in (
        (LEVEL, Tone.LEVEL), (FALL, Tone.HIGH),
        (DIP_RISE, Tone.LOW), (DIP_FROM_HIGH, Tone.LOW),
    ):
        got, _ = classify_by_shape(to_contour(synth(shape, base_hz=base_hz)))
        assert got is expected, f"{expected} misread as {got} at {base_hz}Hz"


def test_distance_orders_sensibly():
    level = to_contour(synth(LEVEL))
    fall = to_contour(synth(FALL))
    fall_again = to_contour(synth(FALL, base_hz=135.0))

    assert distance(fall, fall_again) < distance(fall, level), (
        "two falls should be closer to each other than to a flat contour"
    )


def test_normalisation_is_sex_invariant():
    """The whole design rests on this: a male learner scored against a female
    native speaker must not be penalised for the octave between them."""
    male = to_contour(synth(FALL, base_hz=110.0))
    female = to_contour(synth(FALL, base_hz=220.0))

    assert score_against(male, female) >= 90, (
        f"same contour an octave apart scored {score_against(male, female)}"
    )


def test_template_matching_beats_chance():
    templates = build_templates(
        {
            Tone.LEVEL: [to_contour(synth(LEVEL, base_hz=hz)) for hz in (100, 120, 140)],
            Tone.HIGH: [to_contour(synth(FALL, base_hz=hz)) for hz in (100, 120, 140)],
            Tone.LOW: [to_contour(synth(DIP_RISE, base_hz=hz)) for hz in (100, 120, 140)],
        }
    )

    for shape, expected in ((LEVEL, Tone.LEVEL), (FALL, Tone.HIGH), (DIP_RISE, Tone.LOW)):
        detected, confidence = classify_by_template(to_contour(synth(shape, base_hz=185.0)), templates)
        assert detected is expected, f"expected {expected}, got {detected}"
        assert confidence > 0.1


def test_short_clip_degrades_quietly():
    contour = to_contour(Clip(np.zeros(1600, dtype=np.float32), SR))
    assert contour.voiced_fraction == 0.0
    assert contour.range_st == 0.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--no-header"]))
