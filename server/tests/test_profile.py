"""Profile and drill-selection behaviour.

The claim being tested is the app's core promise: that it notices what you're
bad at and drills that instead of a fixed syllabus.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gorapakora.phrases import load
from gorapakora.profile import Profile

CSV = Path(__file__).resolve().parents[2] / "data" / "phrases.csv"


@pytest.fixture
def bank():
    return load(CSV)


@pytest.fixture
def profile():
    with tempfile.TemporaryDirectory() as tmp:
        p = Profile(Path(tmp) / "profile.db")
        yield p
        p.close()


def test_mastery_rises_with_success(profile):
    for _ in range(10):
        profile.record("T005", 90, passed=["tone-low"], failed=[])
    state = {c.contrast: c for c in profile.contrasts()}["tone-low"]
    assert state.mastery > 0.9
    assert not state.weak


def test_mastery_falls_with_failure(profile):
    for _ in range(10):
        profile.record("T005", 30, passed=[], failed=["tone-low"])
    state = {c.contrast: c for c in profile.contrasts()}["tone-low"]
    assert state.mastery < 0.1
    assert state.weak


def test_recovery_is_not_dragged_down_by_old_failures(profile):
    """A habit you fixed should stop counting against you within a few sessions."""
    for _ in range(20):
        profile.record("T005", 30, passed=[], failed=["tone-low"])
    for _ in range(12):
        profile.record("T005", 95, passed=["tone-low"], failed=[])

    state = {c.contrast: c for c in profile.contrasts()}["tone-low"]
    assert state.mastery > 0.9, (
        f"mastery stuck at {state.mastery:.2f} — a raw success rate would sit near 0.37"
    )


def test_drills_skew_toward_the_weak_contrast(profile, bank):
    """Simulate someone solid on aspiration but failing low tone."""
    for _ in range(15):
        profile.record("T005", 20, passed=[], failed=["tone-low"])
        profile.record("C015", 95, passed=["aspiration"], failed=[])
        profile.record("C025", 95, passed=["gemination"], failed=[])

    drills = profile.choose_drills(bank, count=20, seed=7)
    low_tone = sum(1 for p in drills if "tone-low" in p.contrasts)

    assert low_tone >= 6, (
        f"only {low_tone}/20 drills targeted the failing contrast — "
        f"selection is not responding to the profile"
    )


def test_drill_selection_returns_no_duplicates(profile, bank):
    drills = profile.choose_drills(bank, count=15, seed=3)
    assert len(drills) == 15
    assert len({p.id for p in drills}) == 15


def test_minimal_pair_targets_weak_tone(profile, bank):
    for _ in range(15):
        profile.record("T005", 20, passed=[], failed=["tone-low"])

    pair = profile.choose_minimal_pair(bank, seed=1)
    assert pair is not None
    assert any("tone-low" in p.contrasts for p in pair), (
        "minimal pair ignored the weakest contrast"
    )


def test_cold_start_still_returns_drills(profile, bank):
    """A brand-new profile has no state at all; it must still produce a session."""
    drills = profile.choose_drills(bank, count=12, seed=1)
    assert len(drills) == 12


def test_calibration_roundtrip(profile):
    assert not profile.calibrated
    profile.set_median_f0(112.5)
    assert profile.calibrated
    assert profile.median_f0() == pytest.approx(112.5)


def test_summary_reports_recent_average(profile):
    for score in (50, 60, 70, 80):
        profile.record("T005", score, passed=["tone-low"], failed=[])
    summary = profile.summary()
    assert summary["attempts"] == 4
    assert summary["recent_average"] == pytest.approx(65.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--no-header"]))
