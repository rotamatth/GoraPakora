"""The phrase bank.

`data/phrases.csv` is the single source of truth. Rather than maintaining a
parallel table of "what does this phrase test", we read it back out of the
pronunciation spelling — the spelling was designed to encode exactly that:

    à è ì ò ù   low tone
    á é í ó ú   high tone
    kh th ph chh ṭh   genuine aspiration
    doubled consonant  gemination

So correcting a spelling in the CSV automatically corrects what the app drills.
"""

from __future__ import annotations

import csv
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Iterator

from .tone import Tone

COMBINING_GRAVE = "̀"
COMBINING_ACUTE = "́"

ASPIRATED_DIGRAPHS = ("chh", "kh", "th", "ph", "ṭh", "ḍh")
CONSONANTS = "kgcjṭḍtdpbnmṇlrṛsšvyh"


class Section(StrEnum):
    TONE = "TONE"
    CONSONANT = "CONSONANT"
    GRAMMAR = "GRAMMAR"
    DAILY = "DAILY"
    PROSODY = "PROSODY"


# Single words can be measured directly — the whole clip is the target segment.
# Sentences need the target located first, which V1 does via ASR rather than
# by slicing acoustics, so they are scored on transcript + overall contour.
DRILLABLE = {Section.TONE, Section.CONSONANT}


@dataclass(frozen=True)
class Phrase:
    id: str
    section: Section
    gurmukhi: str
    gp: str
    english: str
    tests: str
    notes: str

    expected_tone: Tone = Tone.LEVEL
    has_aspiration: bool = False
    has_geminate: bool = False
    has_retroflex: bool = False
    has_nasal: bool = False

    audio: Path | None = None
    takes: list[Path] = field(default_factory=list)

    @property
    def drillable(self) -> bool:
        return self.section in DRILLABLE

    @property
    def word_count(self) -> int:
        return len(self.gp.split())

    @property
    def contrasts(self) -> list[str]:
        """Which trainable contrasts this phrase exercises."""
        out = []
        if self.expected_tone is not Tone.LEVEL:
            out.append(f"tone-{self.expected_tone}")
        if self.has_aspiration:
            out.append("aspiration")
        if self.has_geminate:
            out.append("gemination")
        if self.has_retroflex:
            out.append("retroflex")
        if self.has_nasal:
            out.append("nasal")
        return out


def _detect_tone(gp: str) -> Tone:
    decomposed = unicodedata.normalize("NFD", gp)
    if COMBINING_GRAVE in decomposed:
        return Tone.LOW
    if COMBINING_ACUTE in decomposed:
        return Tone.HIGH
    return Tone.LEVEL


def _detect_aspiration(gp: str) -> bool:
    return any(d in gp.lower() for d in ASPIRATED_DIGRAPHS)


def _detect_geminate(gp: str) -> bool:
    """Doubled *consonants* only.

    Doubled vowels (aa, ii, uu) mark length in this spelling, not gemination —
    the diacritic slot was freed for tone precisely so vowels could double.
    """
    stripped = unicodedata.normalize("NFD", gp.lower())
    stripped = "".join(c for c in stripped if not unicodedata.combining(c))
    return any(
        a == b and a in CONSONANTS
        for a, b in zip(stripped, stripped[1:])
    )


def _detect_retroflex(gp: str) -> bool:
    return any(c in gp for c in "ṭḍṇṛ")


def _detect_nasal(gp: str) -> bool:
    decomposed = unicodedata.normalize("NFD", gp)
    return "̃" in decomposed  # combining tilde


def load(csv_path: str | Path, audio_dir: str | Path | None = None) -> "PhraseBank":
    audio_dir = Path(audio_dir) if audio_dir else None
    phrases: list[Phrase] = []

    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("id"):
                continue
            gp = row["gp"].strip()
            pid = row["id"].strip()

            clip = None
            takes: list[Path] = []
            if audio_dir:
                candidate = audio_dir / f"{pid}.wav"
                clip = candidate if candidate.exists() else None
                takes = sorted(audio_dir.glob(f"{pid}-take*.wav"))

            phrases.append(
                Phrase(
                    id=pid,
                    section=Section(row["section"].strip()),
                    gurmukhi=row["gurmukhi"].strip(),
                    gp=gp,
                    english=row["english"].strip(),
                    tests=row.get("tests", "").strip(),
                    notes=row.get("notes", "").strip(),
                    expected_tone=_detect_tone(gp),
                    has_aspiration=_detect_aspiration(gp),
                    has_geminate=_detect_geminate(gp),
                    has_retroflex=_detect_retroflex(gp),
                    has_nasal=_detect_nasal(gp),
                    audio=clip,
                    takes=takes,
                )
            )

    return PhraseBank(phrases)


class PhraseBank:
    def __init__(self, phrases: list[Phrase]) -> None:
        self._phrases = phrases
        self._by_id = {p.id: p for p in phrases}

    def __len__(self) -> int:
        return len(self._phrases)

    def __iter__(self) -> Iterator[Phrase]:
        return iter(self._phrases)

    def __getitem__(self, phrase_id: str) -> Phrase:
        return self._by_id[phrase_id]

    def get(self, phrase_id: str) -> Phrase | None:
        return self._by_id.get(phrase_id)

    def section(self, section: Section) -> list[Phrase]:
        return [p for p in self._phrases if p.section is section]

    def drillable(self) -> list[Phrase]:
        return [p for p in self._phrases if p.drillable]

    def with_contrast(self, contrast: str) -> list[Phrase]:
        return [p for p in self._phrases if contrast in p.contrasts]

    def with_audio(self) -> list[Phrase]:
        return [p for p in self._phrases if p.audio or p.takes]

    def tone_examples(self) -> dict[Tone, list[Phrase]]:
        """Grouped single-word phrases, for building classifier templates.

        Drawn from every drillable phrase rather than the TONE section alone.
        The TONE section is deliberately weighted toward marked tones (it exists
        to teach them), which leaves only ten level-tone words — too few for a
        stable template. The CONSONANT section is almost entirely level-tone, so
        including it balances the three classes.
        """
        groups: dict[Tone, list[Phrase]] = {t: [] for t in Tone}
        for p in self.drillable():
            groups[p.expected_tone].append(p)
        return groups

    def minimal_pairs(self) -> list[tuple[Phrase, Phrase]]:
        """Phrases differing only in tone — the sharpest possible drill.

        Found by stripping tone marks and grouping on what remains: ਕੋੜਾ/ਘੋੜਾ/ਕੋਹੜਾ
        all reduce to "koṛaa".
        """
        def skeleton(p: Phrase) -> str:
            d = unicodedata.normalize("NFD", p.gp.lower())
            return "".join(
                c for c in d
                if c not in (COMBINING_GRAVE, COMBINING_ACUTE) and not unicodedata.combining(c)
            )

        # One representative per (skeleton, tone). The same word can appear in
        # two sections — ਕਰ is both T004 and C016 — and without this the same
        # drill is emitted twice.
        buckets: dict[str, dict[Tone, Phrase]] = {}
        for p in self.drillable():
            buckets.setdefault(skeleton(p), {}).setdefault(p.expected_tone, p)

        pairs = []
        for group in buckets.values():
            members = list(group.values())
            for i, a in enumerate(members):
                for b in members[i + 1 :]:
                    pairs.append((a, b))
        return pairs
