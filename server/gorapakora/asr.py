"""Punjabi speech recognition via faster-whisper.

Used for the conversational mode, where we need to know *what* was said before
judging how it was said. Two deliberate limits:

  - The model is loaded lazily and kept at "small". On 8GB, medium competes with
    everything else for memory and the accuracy gain on single learner phrases
    doesn't pay for the swapping.
  - Whisper transcribes Punjabi into Gurmukhi. The learner never sees Gurmukhi —
    that was the whole premise — but it's the right internal representation for
    comparison, because the CSV carries the same script for every phrase.

Whisper on learner-accented Punjabi is mediocre and we don't pretend otherwise:
a transcript mismatch is treated as *weak evidence*, never as a verdict. The
acoustic measurements in tone.py / vot.py / timing.py are the real scoring.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

from .audio import Clip

# Below this similarity we say the words didn't match; above it we accept.
# Set loosely on purpose — Whisper drops Gurmukhi vowel signs constantly, and a
# false "you said the wrong word" is far more damaging to a learner than a miss.
MATCH_THRESHOLD = 0.62

_PUNCT = re.compile(r"[।॥,.?!\"'()\[\]{}:;\-–—]")


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    confidence: float

    def __bool__(self) -> bool:
        return bool(self.text.strip())


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel

    size = os.getenv("WHISPER_MODEL", "small")
    compute = os.getenv("WHISPER_COMPUTE", "int8")
    return WhisperModel(size, device="cpu", compute_type=compute)


def transcribe(clip: Clip, language: str = "pa") -> Transcript:
    segments, info = _model().transcribe(
        clip.samples.astype(np.float32),
        language=language,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    segments = list(segments)
    text = " ".join(s.text.strip() for s in segments).strip()

    # avg_logprob is per-segment; average it into something roughly 0-1.
    if segments:
        mean_logprob = sum(s.avg_logprob for s in segments) / len(segments)
        confidence = float(np.clip(np.exp(mean_logprob), 0.0, 1.0))
    else:
        confidence = 0.0

    return Transcript(text=text, language=info.language, confidence=confidence)


def normalise(text: str) -> str:
    """Strip everything that Whisper is unreliable about.

    Vowel signs and nukta are dropped frequently enough that keeping them would
    make almost every learner utterance look wrong.
    """
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def similarity(heard: str, expected: str) -> float:
    return SequenceMatcher(None, normalise(heard), normalise(expected)).ratio()


def matches(heard: str, expected: str, threshold: float = MATCH_THRESHOLD) -> bool:
    return similarity(heard, expected) >= threshold


def word_diff(heard: str, expected: str) -> list[dict]:
    """Per-word alignment, so the UI can point at the word that went wrong.

    Returned as evidence for the tutor to weigh, not as a score.
    """
    heard_words = normalise(heard).split()
    expected_words = normalise(expected).split()
    matcher = SequenceMatcher(None, expected_words, heard_words)

    out: list[dict] = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            out.extend({"word": w, "status": "ok"} for w in expected_words[i1:i2])
        elif op == "replace":
            for k in range(i1, i2):
                heard_word = heard_words[j1 + (k - i1)] if j1 + (k - i1) < j2 else None
                out.append(
                    {"word": expected_words[k], "status": "wrong", "heard": heard_word}
                )
        elif op == "delete":
            out.extend({"word": w, "status": "missing"} for w in expected_words[i1:i2])
        elif op == "insert":
            out.extend({"word": w, "status": "extra"} for w in heard_words[j1:j2])
    return out


def warm_up() -> None:
    """Force model download/load at startup rather than on the first attempt."""
    _model()
