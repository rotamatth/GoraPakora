"""Learner profile: what you get wrong, and what to drill because of it.

This is the difference between a tutor and a quiz. Every attempt updates a
per-contrast mastery estimate, and the next session's drills are chosen from
those estimates rather than from a fixed syllabus.

Mastery is an exponential moving average rather than a raw success rate, so a
habit you fixed three weeks ago stops dragging your score down, and a
regression shows up within a few attempts instead of being diluted by history.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .phrases import Phrase, PhraseBank

# How fast mastery responds to a new attempt. 0.25 ≈ the last ~8 attempts
# dominate — responsive enough to catch regression, smooth enough to ignore
# one bad recording.
EMA_ALPHA = 0.25

# Below this a contrast is "weak" and gets drill priority.
WEAK_THRESHOLD = 0.7

# A contrast unseen for this long resurfaces regardless of mastery, because
# pronunciation habits decay without rehearsal.
STALE_AFTER_S = 5 * 24 * 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        REAL NOT NULL,
    phrase_id TEXT NOT NULL,
    overall   INTEGER NOT NULL,
    passed    TEXT NOT NULL,
    failed    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_ts ON attempts(ts);
CREATE INDEX IF NOT EXISTS idx_attempts_phrase ON attempts(phrase_id);

CREATE TABLE IF NOT EXISTS contrast_state (
    contrast  TEXT PRIMARY KEY,
    mastery   REAL NOT NULL DEFAULT 0.0,
    attempts  INTEGER NOT NULL DEFAULT 0,
    last_seen REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS calibration (
    key   TEXT PRIMARY KEY,
    value REAL NOT NULL
);
"""


@dataclass
class ContrastState:
    contrast: str
    mastery: float
    attempts: int
    last_seen: float

    @property
    def weak(self) -> bool:
        return self.mastery < WEAK_THRESHOLD

    @property
    def stale(self) -> bool:
        return (time.time() - self.last_seen) > STALE_AFTER_S

    @property
    def confident(self) -> bool:
        """Mastery from under five attempts is noise, not a measurement."""
        return self.attempts >= 5


class Profile:
    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    # --- calibration ---------------------------------------------------------

    def set_median_f0(self, hz: float) -> None:
        """Store the learner's median pitch, measured from their baseline clips.

        Without this every tone score is computed against the clip's own median,
        which works for shape but loses where the contour sits in their range.
        """
        self._db.execute(
            "INSERT INTO calibration(key, value) VALUES('median_f0', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (hz,),
        )
        self._db.commit()

    def median_f0(self) -> float | None:
        row = self._db.execute(
            "SELECT value FROM calibration WHERE key = 'median_f0'"
        ).fetchone()
        return float(row["value"]) if row else None

    @property
    def calibrated(self) -> bool:
        return self.median_f0() is not None

    # --- recording attempts --------------------------------------------------

    def record(self, phrase_id: str, overall: int, passed: list[str], failed: list[str]) -> None:
        now = time.time()
        self._db.execute(
            "INSERT INTO attempts(ts, phrase_id, overall, passed, failed) VALUES(?,?,?,?,?)",
            (now, phrase_id, overall, json.dumps(passed), json.dumps(failed)),
        )

        for contrast, success in [(c, True) for c in passed] + [(c, False) for c in failed]:
            row = self._db.execute(
                "SELECT mastery, attempts FROM contrast_state WHERE contrast = ?", (contrast,)
            ).fetchone()
            target = 1.0 if success else 0.0

            if row is None:
                # Seed at the observed outcome rather than at 0.5, so one
                # success doesn't read as "half mastered".
                mastery, attempts = target, 1
            else:
                mastery = (1 - EMA_ALPHA) * row["mastery"] + EMA_ALPHA * target
                attempts = row["attempts"] + 1

            self._db.execute(
                "INSERT INTO contrast_state(contrast, mastery, attempts, last_seen) "
                "VALUES(?,?,?,?) ON CONFLICT(contrast) DO UPDATE SET "
                "mastery = excluded.mastery, attempts = excluded.attempts, "
                "last_seen = excluded.last_seen",
                (contrast, mastery, attempts, now),
            )

        self._db.commit()

    # --- reading state -------------------------------------------------------

    def contrasts(self) -> list[ContrastState]:
        return [
            ContrastState(r["contrast"], r["mastery"], r["attempts"], r["last_seen"])
            for r in self._db.execute(
                "SELECT contrast, mastery, attempts, last_seen FROM contrast_state"
            )
        ]

    def weakest(self, limit: int = 5) -> list[ContrastState]:
        states = [c for c in self.contrasts() if c.weak]
        states.sort(key=lambda c: (c.mastery, -c.attempts))
        return states[:limit]

    def summary(self) -> dict:
        states = self.contrasts()
        total = self._db.execute("SELECT COUNT(*) n FROM attempts").fetchone()["n"]
        recent = self._db.execute(
            "SELECT AVG(overall) a FROM (SELECT overall FROM attempts ORDER BY ts DESC LIMIT 20)"
        ).fetchone()["a"]
        return {
            "attempts": total,
            "recent_average": round(recent, 1) if recent is not None else None,
            "calibrated": self.calibrated,
            "contrasts": {
                c.contrast: {
                    "mastery": round(c.mastery, 3),
                    "attempts": c.attempts,
                    "confident": c.confident,
                }
                for c in sorted(states, key=lambda c: c.mastery)
            },
        }

    def history(self, contrast: str | None = None, limit: int = 200) -> list[dict]:
        rows = self._db.execute(
            "SELECT ts, phrase_id, overall, passed, failed FROM attempts ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()
        out = []
        for r in rows:
            passed, failed = json.loads(r["passed"]), json.loads(r["failed"])
            if contrast and contrast not in passed and contrast not in failed:
                continue
            out.append(
                {
                    "ts": r["ts"],
                    "phrase_id": r["phrase_id"],
                    "overall": r["overall"],
                    "passed": passed,
                    "failed": failed,
                }
            )
        return out

    # --- drill selection -----------------------------------------------------

    def _priority(self, phrase: Phrase, states: dict[str, ContrastState]) -> float:
        """Higher is more worth drilling right now."""
        if not phrase.contrasts:
            return 0.1

        score = 0.0
        for contrast in phrase.contrasts:
            state = states.get(contrast)
            if state is None:
                score += 0.8  # never attempted — worth establishing a baseline
                continue
            score += (1.0 - state.mastery) ** 2  # weak contrasts dominate
            if state.stale:
                score += 0.35
            if not state.confident:
                score += 0.2

        return score / math.sqrt(len(phrase.contrasts))

    def choose_drills(
        self,
        bank: PhraseBank,
        count: int = 12,
        require_audio: bool = False,
        seed: int | None = None,
    ) -> list[Phrase]:
        """Pick this session's warm-up set.

        Weighted sampling rather than strict top-N: always drilling the single
        worst contrast is demoralising and overfits to one motor pattern. The
        weighting still means weak contrasts show up far more often.
        """
        rng = random.Random(seed)
        states = {c.contrast: c for c in self.contrasts()}

        candidates = bank.drillable()
        if require_audio:
            with_audio = [p for p in candidates if p.audio or p.takes]
            if with_audio:
                candidates = with_audio

        if not candidates:
            return []

        weights = [self._priority(p, states) for p in candidates]
        chosen: list[Phrase] = []
        pool = list(zip(candidates, weights))

        while pool and len(chosen) < count:
            total = sum(w for _, w in pool)
            if total <= 0:
                chosen.extend(p for p, _ in pool[: count - len(chosen)])
                break
            r = rng.uniform(0, total)
            acc = 0.0
            for i, (phrase, weight) in enumerate(pool):
                acc += weight
                if acc >= r:
                    chosen.append(phrase)
                    pool.pop(i)
                    break

        return chosen

    def choose_minimal_pair(self, bank: PhraseBank, seed: int | None = None):
        """A minimal pair targeting the weakest tone contrast.

        Minimal pairs are the sharpest drill available: identical words where
        only pitch decides the meaning, so there is nowhere to hide.
        """
        rng = random.Random(seed)
        pairs = bank.minimal_pairs()
        if not pairs:
            return None

        weak = {c.contrast for c in self.weakest(limit=3)}
        targeted = [
            pair for pair in pairs
            if any(f"tone-{p.expected_tone}" in weak for p in pair)
        ]
        return rng.choice(targeted or pairs)
