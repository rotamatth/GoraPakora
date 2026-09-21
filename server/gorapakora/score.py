"""Combine the individual measurements into one assessment.

Weighting is deliberate: tone carries the most weight whenever a phrase has a
marked tone, because tone is what makes a learner sound foreign even when every
segment is correct. Aspiration and consonant length matter, but a listener
forgives them long before they forgive a flat ਘਰ.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import timing as timing_mod
from . import tone as tone_mod
from . import vot as vot_mod
from .audio import Clip
from .phrases import Phrase
from .tone import Contour, Tone

# Relative weights when a component applies. Renormalised over whichever
# components actually ran, so a phrase with no geminate isn't penalised for it.
WEIGHTS = {"tone": 0.5, "aspiration": 0.28, "timing": 0.22}

# A marked tone that comes out as the wrong tone is a different word, not a
# rough edge. Cap the overall score so the UI can never call that a pass.
WRONG_TONE_CEILING = 45


@dataclass
class Assessment:
    phrase_id: str
    overall: int
    tone: tone_mod.ToneResult | None = None
    vot: vot_mod.VotResult | None = None
    timing: timing_mod.TimingResult | None = None
    transcript: str | None = None
    notes: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    passed: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.overall >= 85:
            return "good"
        if self.overall >= 60:
            return "close"
        return "again"

    @property
    def headline(self) -> str:
        """The single thing to tell the learner. More than one note at a time
        is noise — they can only fix one motor habit per attempt."""
        if self.notes:
            return self.notes[0]
        return "Recorded."

    def to_dict(self) -> dict:
        return {
            "phrase_id": self.phrase_id,
            "overall": self.overall,
            "verdict": self.verdict,
            "headline": self.headline,
            "notes": self.notes,
            "failed": self.failed,
            "passed": self.passed,
            "transcript": self.transcript,
            "tone": None
            if not self.tone
            else {
                "score": self.tone.score,
                "detected": str(self.tone.detected),
                "expected": str(self.tone.expected),
                "confidence": round(self.tone.confidence, 3),
                "correct": self.tone.correct,
                "learner_contour": [round(v, 3) for v in self.tone.learner.values.tolist()],
                "reference_contour": (
                    [round(v, 3) for v in self.tone.reference.values.tolist()]
                    if self.tone.reference
                    else None
                ),
            },
            "aspiration": None
            if not self.vot
            else {
                "score": self.vot.score,
                "vot_ms": round(self.vot.vot_ms, 1) if self.vot.vot_ms else None,
                "correct": self.vot.correct,
            },
            "timing": None
            if not self.timing
            else {
                "score": self.timing.score,
                "closure_ms": round(self.timing.closure_ms, 1) if self.timing.closure_ms else None,
                "correct": self.timing.correct,
            },
        }


def assess(
    clip: Clip,
    phrase: Phrase,
    reference_contour: Contour | None = None,
    tone_templates: dict[Tone, Contour] | None = None,
    reference_closure_ratio: float | None = None,
    speaker_median_hz: float | None = None,
    transcript: str | None = None,
) -> Assessment:
    parts: dict[str, int] = {}
    notes: list[str] = []
    failed: list[str] = []
    passed: list[str] = []

    tone_result = None
    vot_result = None
    timing_result = None

    # --- tone: always run, since every phrase has one, even level ---
    tone_result = tone_mod.analyse(
        clip,
        expected=phrase.expected_tone,
        word=phrase.gp,
        reference=reference_contour,
        templates=tone_templates,
        speaker_median_hz=speaker_median_hz,
    )
    parts["tone"] = tone_result.score
    key = f"tone-{phrase.expected_tone}"
    if tone_result.correct:
        passed.append(key)
    else:
        failed.append(key)
        notes.append(tone_result.note)

    # --- aspiration: only where the word actually has an aspirated stop ---
    if phrase.drillable:
        vot_result = vot_mod.analyse(clip, phrase.has_aspiration, phrase.gp)
        if vot_result.vot_ms is not None:
            parts["aspiration"] = vot_result.score
            if vot_result.correct:
                passed.append("aspiration")
            else:
                failed.append("aspiration")
                notes.append(vot_result.note)

    # --- consonant length ---
    if phrase.drillable and phrase.has_geminate:
        timing_result = timing_mod.analyse(
            clip, True, phrase.gp, reference_ratio=reference_closure_ratio
        )
        if timing_result.closure_ratio is not None:
            parts["timing"] = timing_result.score
            if timing_result.correct:
                passed.append("gemination")
            else:
                failed.append("gemination")
                notes.append(timing_result.note)

    # Weighted mean over whichever components ran.
    total_weight = sum(WEIGHTS[k] for k in parts)
    overall = (
        int(round(sum(parts[k] * WEIGHTS[k] for k in parts) / total_weight))
        if total_weight
        else 0
    )

    if phrase.expected_tone is not Tone.LEVEL and tone_result and not tone_result.correct:
        overall = min(overall, WRONG_TONE_CEILING)

    if not notes:
        notes.append(f"Clean. {phrase.gp} — {phrase.english}")

    return Assessment(
        phrase_id=phrase.id,
        overall=overall,
        tone=tone_result,
        vot=vot_result,
        timing=timing_result,
        transcript=transcript,
        notes=notes,
        failed=failed,
        passed=passed,
    )
