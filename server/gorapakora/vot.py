"""Voice Onset Time — the aspiration measurement.

VOT is the gap between a stop's burst and the start of voicing in the following
vowel. It is the single most reliable acoustic cue for aspiration, and it is
where English speakers make their most consistent Punjabi error.

English aspirates voiceless stops word-initially as a matter of course: the /k/
in "car" carries 60-80ms of VOT. Punjabi treats that same 60-80ms as a
*different phoneme*. So an English speaker saying ਕਰ (kar, "do") produces
something a Punjabi ear hears as ਖਰ — they have said a different word without
noticing, and no amount of vocabulary study fixes it, because the error is
motor, not lexical.

Rough VOT bands for Punjabi voiceless stops:

    unaspirated  ਕ ਟ ਤ ਪ ਚ      10-30 ms
    aspirated    ਖ ਠ ਥ ਫ ਛ      55-100 ms
    English initial /k/          60-80 ms   <- the trap
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .audio import Clip
from .tone import extract_f0

# Above this, a Punjabi listener hears aspiration. Sits in the empty band
# between the two distributions rather than at either edge.
ASPIRATION_THRESHOLD_MS = 45.0

# Burst energy concentrates well above the vowel's first two formants.
BURST_BAND_HZ = (2000, 8000)


@dataclass(frozen=True)
class VotResult:
    vot_ms: float | None
    aspirated: bool | None
    expected_aspirated: bool
    score: int
    note: str

    @property
    def correct(self) -> bool:
        return self.aspirated is self.expected_aspirated


def _find_burst(clip: Clip) -> int | None:
    """Locate the release burst as the sharpest rise in high-frequency energy.

    A stop release is broadband and abrupt; onset strength restricted to the
    2-8kHz band picks it out while ignoring the vowel's own energy.
    """
    hop = 64  # 4ms at 16kHz — VOT differences of interest are ~30ms
    spec = np.abs(
        librosa.stft(clip.samples, n_fft=512, hop_length=hop, window="hann")
    )
    freqs = librosa.fft_frequencies(sr=clip.sr, n_fft=512)
    band = (freqs >= BURST_BAND_HZ[0]) & (freqs <= BURST_BAND_HZ[1])

    onset = librosa.onset.onset_strength(S=librosa.amplitude_to_db(spec[band], ref=np.max))
    if onset.size == 0 or not np.any(onset > 0):
        return None

    # Earliest strong onset, not the strongest: the burst precedes the vowel,
    # and the vowel usually carries more total energy.
    threshold = 0.55 * onset.max()
    strong = np.flatnonzero(onset >= threshold)
    return int(strong[0] * hop) if strong.size else None


def _find_voicing_onset(clip: Clip) -> int | None:
    """First sample at which Praat reports periodic voicing."""
    time_step = 0.004
    times, f0 = extract_f0(clip, time_step=time_step)
    voiced = np.flatnonzero(f0 > 0)
    if voiced.size == 0:
        return None

    # Require three consecutive voiced frames so a single spurious frame in the
    # burst's noise doesn't register as the vowel starting.
    for i in range(len(voiced) - 2):
        if voiced[i + 2] - voiced[i] == 2:
            return int(times[voiced[i]] * clip.sr)
    return int(times[voiced[0]] * clip.sr)


def measure(clip: Clip) -> float | None:
    """VOT in milliseconds, or None if the landmarks aren't findable."""
    burst = _find_burst(clip)
    voicing = _find_voicing_onset(clip)
    if burst is None or voicing is None or voicing <= burst:
        return None

    vot_ms = 1000.0 * (voicing - burst) / clip.sr
    # Beyond this we've almost certainly found the wrong landmark pair.
    return vot_ms if vot_ms < 250.0 else None


def analyse(clip: Clip, expected_aspirated: bool, word: str) -> VotResult:
    vot_ms = measure(clip)

    if vot_ms is None:
        return VotResult(
            vot_ms=None,
            aspirated=None,
            expected_aspirated=expected_aspirated,
            score=0,
            note="Couldn't find the consonant release — record again, a bit closer to the mic.",
        )

    aspirated = vot_ms > ASPIRATION_THRESHOLD_MS
    correct = aspirated == expected_aspirated

    # Distance past the threshold in the right direction, saturating at 40ms.
    margin = abs(vot_ms - ASPIRATION_THRESHOLD_MS)
    score = int(round(100 * min(1.0, margin / 40.0))) if correct else int(
        round(35 * max(0.0, 1.0 - margin / 40.0))
    )

    if correct:
        note = f"Aspiration correct on {word} ({vot_ms:.0f}ms)."
    elif aspirated:
        note = (
            f"Too much air on {word} — {vot_ms:.0f}ms, needs under "
            f"{ASPIRATION_THRESHOLD_MS:.0f}ms. This is the English habit: you aspirate "
            f"initial stops automatically. Hold a hand in front of your mouth — you "
            f"should feel no puff."
        )
    else:
        note = (
            f"Not enough air on {word} — {vot_ms:.0f}ms, needs over "
            f"{ASPIRATION_THRESHOLD_MS:.0f}ms. Push a real puff of breath out with it."
        )

    return VotResult(vot_ms, aspirated, expected_aspirated, score, note)
