"""The conversational tutor.

One rule governs this module: **the model never generates Punjabi.**

Every Punjabi string the learner sees or hears comes from the phrase bank, which
a native speaker reviewed and recorded. The model's job is to pick the next
phrase from a supplied shortlist and explain things in English. That buys three
things:

  1. The app cannot teach wrong Punjabi. An LLM inventing Punjabi will produce
     Hindi-Urdu vocabulary and flat, toneless phrasing, which is exactly the
     accent we're trying to avoid.
  2. Audio always exists, because the bank is what was recorded.
  3. Swapping Gemini for a small local model barely degrades anything, since
     selecting from a shortlist and writing English is a far lower bar than
     generating good Punjabi. That's the route to a zero-cost setup.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Protocol

from .phrases import Phrase, PhraseBank, Section
from .profile import Profile

MAX_SHORTLIST = 12
MAX_HISTORY_TURNS = 8

SYSTEM_PROMPT = """\
You are a Punjabi conversation tutor. Your student is an English speaker learning \
spoken Majhi Punjabi. He is NOT learning the Gurmukhi script — never show it to him. \
Punjabi is written for him in a pronunciation spelling where `à` marks low tone, \
`á` marks high tone, doubled vowels are long, and a dot under a letter means retroflex.

ABSOLUTE RULE: never invent or write Punjabi of your own. Every Punjabi phrase you \
give the student must be chosen from the CANDIDATES list by its id. If nothing fits, \
pick the closest candidate and steer the conversation toward it.

Your English should be warm, short and concrete. You are a person having a \
conversation, not a textbook. Do not praise reflexively — say what was good and what \
was off. One correction per turn, the most important one. Grammar is explained only \
when the student has just heard the pattern, in one sentence, with no terminology \
beyond what a normal person uses.

Reply with JSON only:
{
  "feedback": "<English reaction to what he just said; 1-2 sentences, may be empty on the first turn>",
  "grammar_note": "<one sentence, or empty string if nothing needs saying>",
  "next_phrase_id": "<id from CANDIDATES>",
  "prompt": "<English framing of what you're asking him to say next; 1 sentence>"
}"""


@dataclass
class Turn:
    role: str  # "student" | "tutor"
    text: str
    phrase_id: str | None = None


@dataclass
class TutorReply:
    feedback: str
    grammar_note: str
    next_phrase: Phrase
    prompt: str

    def to_dict(self) -> dict:
        return {
            "feedback": self.feedback,
            "grammar_note": self.grammar_note,
            "prompt": self.prompt,
            "next_phrase": {
                "id": self.next_phrase.id,
                "gp": self.next_phrase.gp,
                "english": self.next_phrase.english,
                "section": str(self.next_phrase.section),
                "contrasts": self.next_phrase.contrasts,
            },
        }


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-flash-latest")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set — copy .env.example to .env")

    def complete(self, system: str, user: str) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.7,
                response_mime_type="application/json",
                max_output_tokens=600,
            ),
        )
        return response.text or ""


class OllamaLLM:
    """Local fallback. Selecting from a shortlist and writing English is within
    reach of a 4B model, which is what makes the migration cheap."""

    def __init__(self, host: str | None = None, model: str | None = None) -> None:
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_MODEL", "gemma3:4b")

    def complete(self, system: str, user: str) -> str:
        import httpx

        response = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.7},
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


def build_llm() -> LLM:
    backend = os.getenv("TUTOR_BACKEND", "gemini").lower()
    return OllamaLLM() if backend == "ollama" else GeminiLLM()


# --- curriculum --------------------------------------------------------------
#
# Ordered by how much speech each pattern unlocks, not by grammatical tidiness.
# A learner who has "to be" plus gender agreement plus tusī̃ can already hold a
# short polite exchange; one who learned the ergative first cannot say hello.

LADDER = [
    "to be",
    "gender",
    "informal",
    "formal",
    "dative",
    "genitive",
    "locative",
    "SOV",
    "question",
    "progressive",
    "perfective",
    "ergative",
    "future",
    "compound verb",
    "negation",
]


def curriculum_level(profile: Profile, bank: PhraseBank) -> int:
    """How far up the ladder the student has earned their way.

    Advancing on attempt count rather than mastery is deliberate: pronunciation
    mastery and grammar exposure move at different speeds, and gating new
    patterns behind a perfect accent would stall the conversation for months.
    """
    attempts = profile.summary()["attempts"]
    return min(len(LADDER), 2 + attempts // 25)


def shortlist(
    bank: PhraseBank,
    profile: Profile,
    scenario: str | None = None,
    level: int | None = None,
    limit: int = MAX_SHORTLIST,
) -> list[Phrase]:
    """Candidate next phrases: in-curriculum, and biased toward weak contrasts."""
    level = level if level is not None else curriculum_level(profile, bank)
    allowed = set(LADDER[:level])

    conversational = [
        p for p in bank
        if p.section in (Section.GRAMMAR, Section.DAILY, Section.PROSODY)
    ]

    in_scope = [
        p for p in conversational
        if p.section is Section.DAILY or any(tag in p.tests for tag in allowed)
    ]
    if not in_scope:
        in_scope = bank.section(Section.DAILY)

    weak = {c.contrast for c in profile.weakest(limit=4)}
    in_scope.sort(
        key=lambda p: (
            -len(set(p.contrasts) & weak),   # exercises something he's failing
            p.word_count,                    # shorter first
        )
    )
    return in_scope[:limit]


def _render_candidates(candidates: list[Phrase]) -> str:
    return "\n".join(
        f"- {p.id}: {p.gp}  =  {p.english}"
        + (f"  [practises: {', '.join(p.contrasts)}]" if p.contrasts else "")
        for p in candidates
    )


def _render_profile(profile: Profile) -> str:
    weak = profile.weakest(limit=4)
    if not weak:
        return "No error history yet — this is an early session."
    return "Currently struggling with: " + ", ".join(
        f"{c.contrast} ({c.mastery:.0%} mastery over {c.attempts} attempts)" for c in weak
    )


def _parse(raw: str, candidates: list[Phrase]) -> tuple[dict, Phrase]:
    """Parse the model's JSON, tolerating fenced output and a bad phrase id."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        brace = re.search(r"\{.*\}", text, re.S)
        data = json.loads(brace.group(0)) if brace else {}

    by_id = {p.id: p for p in candidates}
    chosen = by_id.get(str(data.get("next_phrase_id", "")).strip())
    if chosen is None:
        # The model went off-list. Falling back keeps the session alive and
        # still guarantees the student only ever sees vetted Punjabi.
        chosen = candidates[0]

    return data, chosen


def respond(
    bank: PhraseBank,
    profile: Profile,
    history: list[Turn],
    scenario: str,
    last_assessment: dict | None = None,
    llm: LLM | None = None,
) -> TutorReply:
    llm = llm or build_llm()
    candidates = shortlist(bank, profile, scenario)
    if not candidates:
        raise RuntimeError("no candidate phrases in scope")

    recent = history[-MAX_HISTORY_TURNS:]
    transcript = "\n".join(f"{t.role}: {t.text}" for t in recent) or "(session just started)"

    assessment_block = "No pronunciation data yet."
    if last_assessment:
        bits = [f"overall {last_assessment.get('overall')}/100"]
        if last_assessment.get("failed"):
            bits.append("failed: " + ", ".join(last_assessment["failed"]))
        if last_assessment.get("headline"):
            bits.append(f'measurement said: "{last_assessment["headline"]}"')
        assessment_block = "; ".join(bits)

    user = f"""\
SCENARIO: {scenario}

CONVERSATION SO FAR:
{transcript}

HIS LAST ATTEMPT (acoustic measurement, trust this over your own judgement):
{assessment_block}

HIS ERROR PROFILE:
{_render_profile(profile)}

CANDIDATES (choose next_phrase_id from these ids only):
{_render_candidates(candidates)}
"""

    data, chosen = _parse(llm.complete(SYSTEM_PROMPT, user), candidates)

    return TutorReply(
        feedback=str(data.get("feedback", "")).strip(),
        grammar_note=str(data.get("grammar_note", "")).strip(),
        next_phrase=chosen,
        prompt=str(data.get("prompt", "")).strip() or f"Say: {chosen.english}",
    )


SCENARIOS: dict[str, str] = {
    "greeting": "Meeting someone for the first time. Exchange greetings, names, and how you're doing.",
    "food": "You are a guest and are being fed. Accept, praise the food, and try to decline a fourth roti.",
    "market": "Buying vegetables at a market in Amritsar. Ask prices, say something is expensive, settle on one.",
    "family": "Someone is asking about your family — who they are, where they live.",
    "directions": "You are lost and asking a stranger how to get to the bus stand.",
    "smalltalk": "Waiting somewhere together. Weather, the time, whether you're tired.",
    "learner": "Explaining that you're learning Punjabi and asking them to slow down.",
    "in-laws": "Meeting your partner's mother for the first time. Be extremely polite — use tusī̃ throughout.",
}
