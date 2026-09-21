/**
 * Server calls.
 *
 * Everything here is optional to the Lab loop. When the Mac is asleep or the
 * tunnel is down, drills still run on locally cached phrases and client-side
 * pitch tracking; only scoring precision and chat mode degrade. `online` tracks
 * that so the UI can say which mode it's in rather than just failing.
 */

import { toInt16 } from "./audio.js";

const BASE = ""; // same origin — the API serves the PWA

export const state = { online: false, health: null, medianF0: null };

/**
 * An API failure with its parts kept separate.
 *
 * The server already returns a readable `detail` and a `hint` for the failures
 * a learner can actually do something about (no API key, mic too quiet). Those
 * used to be stringified into the message and rendered raw into a chat bubble.
 * Keeping them as fields lets the UI show the sentence and drop the JSON.
 */
export class ApiError extends Error {
  constructor(status, detail, hint) {
    super(detail || `request failed (${status})`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.hint = hint;
  }
}

async function json(path, options = {}) {
  const response = await fetch(BASE + path, options);
  if (!response.ok) {
    const body = await response.text().catch(() => "");
    let detail = body.slice(0, 300);
    let hint;
    try {
      const parsed = JSON.parse(body);
      detail = parsed.detail || parsed.error || detail;
      hint = parsed.hint;
    } catch (_) { /* not JSON — the raw text is the best we have */ }
    throw new ApiError(response.status, detail, hint);
  }
  return response.json();
}

export async function health() {
  try {
    state.health = await json("/api/health");
    state.online = true;
    // The server owns the calibration; mirror it locally so the offline pitch
    // path normalises against the learner's real range too.
    if (state.health.median_f0) setMedianF0(state.health.median_f0);
  } catch (_) {
    state.online = false;
    state.health = null;
  }
  return state.health;
}

export const getPhrases = () => json("/api/phrases");
export const getSession = (count = 12) => json(`/api/session?count=${count}`);
export const getProgress = () => json("/api/progress");
export const getScenarios = () => json("/api/scenarios");

export function audioUrl(phraseId) {
  return `${BASE}/api/audio/${phraseId}`;
}

export async function submitAttempt(phraseId, samples, sampleRate, { transcribe = false } = {}) {
  const form = new FormData();
  form.append("phrase_id", phraseId);
  form.append("sample_rate", String(sampleRate));
  form.append("transcribe", String(transcribe));
  form.append("audio", new Blob([toInt16(samples).buffer], { type: "application/octet-stream" }), "a.pcm");
  return json("/api/attempt", { method: "POST", body: form });
}

export async function calibrate(samples, sampleRate) {
  const form = new FormData();
  form.append("sample_rate", String(sampleRate));
  form.append("audio", new Blob([toInt16(samples).buffer], { type: "application/octet-stream" }), "a.pcm");
  const result = await json("/api/calibrate", { method: "POST", body: form });
  if (result.median_f0) setMedianF0(result.median_f0);
  return result;
}

export async function chat({ scenario, history, assessment }) {
  return json("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario, history, assessment }),
  });
}

/** Phrases are cached so Lab mode survives losing the server mid-session. */
const CACHE_KEY = "gorapakora.phrases.v1";
const MEDIAN_KEY = "gorapakora.medianF0.v1";

/**
 * The learner's median pitch, mirrored from the server.
 *
 * Tone is scored in semitones relative to this. Without it the client falls
 * back to each clip's own median, which preserves shape but loses where the
 * contour sits in their range — so a contour that is correctly shaped but
 * pitched wrong reads as perfect.
 */
export function setMedianF0(hz) {
  state.medianF0 = hz;
  try { localStorage.setItem(MEDIAN_KEY, String(hz)); } catch (_) { /* private mode */ }
}

export function medianF0() {
  if (state.medianF0) return state.medianF0;
  try {
    const raw = localStorage.getItem(MEDIAN_KEY);
    state.medianF0 = raw ? Number(raw) : null;
  } catch (_) {
    state.medianF0 = null;
  }
  return state.medianF0;
}

export function cachePhrases(phrases) {
  try {
    localStorage.setItem(CACHE_KEY, JSON.stringify({ at: Date.now(), phrases }));
  } catch (_) { /* private mode — cache is a nicety, not a requirement */ }
}

export function cachedPhrases() {
  try {
    const raw = localStorage.getItem(CACHE_KEY);
    return raw ? JSON.parse(raw).phrases : null;
  } catch (_) {
    return null;
  }
}
