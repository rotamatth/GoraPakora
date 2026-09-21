"""Audio loading and conditioning.

Everything downstream assumes mono float32 at ANALYSIS_SR. Nothing in this module
resamples with a lossy codec in the path — compressed audio destroys f0 tracking,
which is the one measurement the whole app rests on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ANALYSIS_SR = 16_000

# Praat needs ~3 pitch periods to report an f0. Below this a clip cannot carry a
# measurable tone contour, so we reject rather than score it.
MIN_DURATION_S = 0.12


class AudioTooShort(ValueError):
    pass


@dataclass(frozen=True)
class Clip:
    samples: np.ndarray  # mono float32, [-1, 1]
    sr: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sr

    def trimmed(self, top_db: float = 35.0) -> "Clip":
        """Strip leading/trailing silence.

        Learners leave long pauses around push-to-talk recordings; those pauses
        would otherwise dominate the time axis when contours get resampled to a
        fixed length, squashing the real contour into a few frames.
        """
        cut, _ = librosa.effects.trim(self.samples, top_db=top_db)
        if len(cut) == 0:
            return self
        return Clip(cut, self.sr)


def load(path: str | Path, sr: int = ANALYSIS_SR) -> Clip:
    samples, native_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if native_sr != sr:
        samples = librosa.resample(samples, orig_sr=native_sr, target_sr=sr)
    return Clip(np.ascontiguousarray(samples, dtype=np.float32), sr)


def from_pcm(raw: bytes, sr: int, dtype: str = "int16") -> Clip:
    """Decode raw PCM posted by the browser's AudioWorklet.

    The client sends uncompressed PCM on purpose. iOS MediaRecorder only emits
    AAC, and AAC's psychoacoustic model discards exactly the low-energy periodic
    detail that pitch tracking needs.
    """
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if dtype == "int16":
        samples /= 32768.0
    if sr != ANALYSIS_SR:
        samples = librosa.resample(samples, orig_sr=sr, target_sr=ANALYSIS_SR)
    return Clip(np.ascontiguousarray(samples, dtype=np.float32), ANALYSIS_SR)


def require_analysable(clip: Clip) -> Clip:
    clip = clip.trimmed()
    if clip.duration < MIN_DURATION_S:
        raise AudioTooShort(
            f"clip is {clip.duration * 1000:.0f}ms after trimming; "
            f"need at least {MIN_DURATION_S * 1000:.0f}ms"
        )
    return clip


def split_on_silence(
    clip: Clip,
    min_gap_s: float = 2.0,
    top_db: float = 35.0,
) -> list[Clip]:
    """Cut one long recording session into its individual phrases.

    The recording guide asks the speaker for 3s between entries and a short pause
    between the three takes of one entry. A 2s threshold splits between entries
    while keeping each entry's three takes together.
    """
    intervals = librosa.effects.split(clip.samples, top_db=top_db)
    if len(intervals) == 0:
        return []

    min_gap = int(min_gap_s * clip.sr)
    spans: list[list[int]] = []
    prev_end = None

    for start, end in intervals:
        if prev_end is None or (start - prev_end) >= min_gap:
            spans.append([start, end])
        else:
            spans[-1][1] = end
        prev_end = end

    # Each group is a contiguous slice of the original, not a concatenation of
    # its loud parts. Two reasons: the silence *inside* a group is meaningful —
    # it's the gap between the three takes, which is how takes get split later —
    # and a stop's closure is itself a silence, so stitching around silences
    # would erase the very duration that gemination scoring measures.
    return [Clip(clip.samples[a:b], clip.sr) for a, b in spans]
