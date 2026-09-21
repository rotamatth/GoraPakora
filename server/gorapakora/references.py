"""Native reference contours — the answer key.

Turns the native speaker's recordings into the things scoring compares against:
one pitch contour per phrase, one averaged template per tone class, and one
closure ratio per geminate word.

Building these means running Praat over ~900 clips, so results are cached to
disk and rebuilt only when the audio changes. The app runs without any of it —
scoring falls back to the shape heuristic — which is what lets everything else
be built and tested before the recording session happens.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import timing as timing_mod
from .audio import load
from .phrases import PhraseBank
from .tone import Contour, Tone, build_templates, to_contour

log = logging.getLogger(__name__)

CACHE_NAME = "references.npz"


@dataclass
class ReferenceStore:
    contours: dict[str, Contour]
    templates: dict[Tone, Contour]
    closure_ratios: dict[str, float]
    median_hz: float | None

    @property
    def available(self) -> bool:
        return bool(self.contours)

    @property
    def has_templates(self) -> bool:
        # Fewer than all three classes and template matching would be biased
        # toward whichever tones happen to be present.
        return len(self.templates) == len(Tone)

    def contour(self, phrase_id: str) -> Contour | None:
        return self.contours.get(phrase_id)

    def closure_ratio(self, phrase_id: str) -> float | None:
        return self.closure_ratios.get(phrase_id)

    def summary(self) -> dict:
        return {
            "phrases_with_audio": len(self.contours),
            "tone_templates": sorted(str(t) for t in self.templates),
            "geminate_references": len(self.closure_ratios),
            "speaker_median_hz": round(self.median_hz, 1) if self.median_hz else None,
        }


def empty() -> ReferenceStore:
    return ReferenceStore({}, {}, {}, None)


def build(bank: PhraseBank, audio_dir: str | Path) -> ReferenceStore:
    audio_dir = Path(audio_dir)
    if not audio_dir.exists():
        log.info("no native audio at %s — scoring will use the shape heuristic", audio_dir)
        return empty()

    contours: dict[str, Contour] = {}
    closure_ratios: dict[str, float] = {}
    medians: list[float] = []

    # First pass: the speaker's own median pitch, so her contours are normalised
    # against her range rather than each clip's local median.
    for phrase in bank:
        for path in _clips_for(phrase.id, audio_dir):
            try:
                c = to_contour(load(path))
            except Exception:
                continue
            if c.median_hz > 0:
                medians.append(c.median_hz)

    median_hz = float(np.median(medians)) if medians else None

    for phrase in bank:
        paths = _clips_for(phrase.id, audio_dir)
        if not paths:
            continue

        takes: list[Contour] = []
        ratios: list[float] = []

        for path in paths:
            try:
                clip = load(path)
            except Exception as exc:
                log.warning("could not read %s: %s", path, exc)
                continue

            takes.append(to_contour(clip, speaker_median_hz=median_hz))

            if phrase.has_geminate:
                measured = timing_mod.measure(clip)
                if measured:
                    ratios.append(measured[0])

        if takes:
            # Average the three takes. One recording is a brittle target; the
            # mean of three is a target with the speaker's own variation in it.
            stacked = np.vstack([t.values for t in takes])
            contours[phrase.id] = Contour(
                values=stacked.mean(axis=0),
                voiced_fraction=float(np.mean([t.voiced_fraction for t in takes])),
                median_hz=float(np.median([t.median_hz for t in takes])),
            )
        if ratios:
            closure_ratios[phrase.id] = float(np.median(ratios))

    examples: dict[Tone, list[Contour]] = {t: [] for t in Tone}
    for tone, phrases in bank.tone_examples().items():
        for p in phrases:
            if p.id in contours:
                examples[tone].append(contours[p.id])

    templates = build_templates({t: v for t, v in examples.items() if v})

    log.info(
        "references: %d phrases, %d tone templates, %d geminates, median %.0fHz",
        len(contours), len(templates), len(closure_ratios), median_hz or 0.0,
    )
    return ReferenceStore(contours, templates, closure_ratios, median_hz)


def _clips_for(phrase_id: str, audio_dir: Path) -> list[Path]:
    """All clips for a phrase: the three takes if split, else a single file."""
    takes = sorted(audio_dir.glob(f"{phrase_id}-take*.wav"))
    if takes:
        return takes
    single = audio_dir / f"{phrase_id}.wav"
    return [single] if single.exists() else []


def save(store: ReferenceStore, cache_dir: str | Path) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / CACHE_NAME

    payload: dict[str, np.ndarray] = {}
    for pid, c in store.contours.items():
        payload[f"c:{pid}"] = c.values
        payload[f"m:{pid}"] = np.array([c.voiced_fraction, c.median_hz])
    for tone, c in store.templates.items():
        payload[f"t:{tone}"] = c.values
    if store.closure_ratios:
        payload["ratio_keys"] = np.array(list(store.closure_ratios), dtype=object)
        payload["ratio_vals"] = np.array(list(store.closure_ratios.values()))
    payload["median_hz"] = np.array([store.median_hz or 0.0])

    np.savez_compressed(path, **payload)
    return path


def load_cache(cache_dir: str | Path) -> ReferenceStore | None:
    path = Path(cache_dir) / CACHE_NAME
    if not path.exists():
        return None

    data = np.load(path, allow_pickle=True)
    contours: dict[str, Contour] = {}
    templates: dict[Tone, Contour] = {}

    for key in data.files:
        if key.startswith("c:"):
            pid = key[2:]
            meta = data[f"m:{pid}"]
            contours[pid] = Contour(data[key], float(meta[0]), float(meta[1]))
        elif key.startswith("t:"):
            templates[Tone(key[2:])] = Contour(data[key], 1.0, 0.0)

    ratios = {}
    if "ratio_keys" in data.files:
        ratios = dict(zip(data["ratio_keys"].tolist(), data["ratio_vals"].tolist()))

    median = float(data["median_hz"][0]) if "median_hz" in data.files else 0.0
    return ReferenceStore(contours, templates, ratios, median or None)
