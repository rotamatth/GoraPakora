/**
 * Microphone capture.
 *
 * Deliberately NOT MediaRecorder. On iOS, MediaRecorder only emits AAC, and
 * AAC's psychoacoustic model discards exactly the low-energy periodic structure
 * that pitch tracking depends on — a compressed recording gives visibly wrong
 * tone contours. So we take raw PCM out of an AudioWorklet and downsample it
 * ourselves.
 *
 * iOS also refuses to start an AudioContext outside a user gesture, so every
 * entry point here must be reached from a tap.
 */

export const TARGET_SR = 16000;

const WORKLET_SOURCE = `
class Tap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) this.port.postMessage(new Float32Array(ch));
    return true;
  }
}
registerProcessor('tap', Tap);
`;

let context = null;
let workletReady = false;

/** Must be called from a click/tap handler. */
export async function unlock() {
  if (!context) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    context = new Ctx();
  }
  if (context.state === "suspended") await context.resume();

  if (!workletReady) {
    const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: "text/javascript" }));
    await context.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    workletReady = true;
  }
  return context;
}

export function audioContext() {
  return context;
}

export function isSupported() {
  return !!(navigator.mediaDevices?.getUserMedia && (window.AudioContext || window.webkitAudioContext));
}

/**
 * Ask for the microphone once, up front, and release it again.
 *
 * Without this the first press-and-hold is spent on a permission dialog: the
 * learner holds, a system prompt steals the gesture, they let go, and the take
 * that comes back is an empty buffer. Priming separately means the first real
 * hold is a real recording.
 */
export async function primeMic() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  stream.getTracks().forEach((t) => t.stop());
  await unlock();
  return true;
}

/** Whether the browser will hand us the mic without prompting. */
export async function micGranted() {
  try {
    const status = await navigator.permissions?.query({ name: "microphone" });
    return status?.state === "granted";
  } catch (_) {
    // Safari doesn't expose the microphone permission name. Assume not granted
    // and let the priming step be a no-op if it already is.
    return false;
  }
}

/**
 * Linear-interpolation downsample to 16 kHz.
 *
 * No anti-alias filter: speech energy above 8 kHz is negligible next to the
 * formant range we care about, and f0 lives two orders of magnitude below the
 * new Nyquist.
 */
export function downsample(input, fromRate, toRate = TARGET_SR) {
  if (!fromRate || !Number.isFinite(fromRate)) return new Float32Array(0);
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const out = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, input.length - 1);
    out[i] = input[lo] + (input[hi] - input[lo]) * (pos - lo);
  }
  return out;
}

export function toInt16(float32) {
  const out = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

export class Recorder {
  constructor({ onLevel } = {}) {
    this.onLevel = onLevel;
    this.chunks = [];
    this.stream = null;
    this.node = null;
    this.source = null;
    this.recording = false;
  }

  /** Resolves when capture is actually running. `stop` waits on it. */
  start() {
    this.startPromise = this._start();
    return this.startPromise;
  }

  async _start() {
    const ctx = await unlock();
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        // All three off: they are tuned for intelligibility on calls and each
        // one distorts amplitude and spectrum in ways that corrupt VOT and
        // closure-duration measurements.
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });

    this.chunks = [];
    this.source = ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(ctx, "tap");

    this.node.port.onmessage = (event) => {
      const frame = event.data;
      this.chunks.push(frame);
      if (this.onLevel) {
        let peak = 0;
        for (let i = 0; i < frame.length; i++) peak = Math.max(peak, Math.abs(frame[i]));
        this.onLevel(peak);
      }
    };

    this.source.connect(this.node);
    // Worklets need a destination path to be pulled, but we don't want to hear
    // ourselves — route through a silent gain node.
    const mute = ctx.createGain();
    mute.gain.value = 0;
    this.node.connect(mute);
    mute.connect(ctx.destination);
    this.mute = mute;

    this.recording = true;
    this.sampleRate = ctx.sampleRate;
  }

  /**
   * Returns null if capture never got going.
   *
   * Releasing the button before `start()` has resolved is the normal case the
   * very first time — the permission dialog is still up. Awaiting the pending
   * start here means we either get a real buffer or an honest null, instead of
   * a zero-length clip with a NaN duration that sails past the length check.
   */
  async stop() {
    this.recording = false;
    try {
      await this.startPromise;
    } catch (_) {
      return null;
    }

    try {
      this.source?.disconnect();
      this.node?.disconnect();
      this.mute?.disconnect();
      this.stream?.getTracks().forEach((t) => t.stop());
    } catch (_) { /* teardown races are harmless */ }

    const total = this.chunks.reduce((n, c) => n + c.length, 0);
    const merged = new Float32Array(total);
    let offset = 0;
    for (const chunk of this.chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    const samples = downsample(merged, this.sampleRate, TARGET_SR);
    if (!samples.length) return null;
    return { samples, sampleRate: TARGET_SR, duration: samples.length / TARGET_SR };
  }
}

/** Playback of a Float32 buffer, for "hear yourself back". */
export async function play(samples, sampleRate = TARGET_SR) {
  const ctx = await unlock();
  const buffer = ctx.createBuffer(1, samples.length, sampleRate);
  buffer.copyToChannel(samples instanceof Float32Array ? samples : Float32Array.from(samples), 0);
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.connect(ctx.destination);
  source.start();
  return new Promise((resolve) => { source.onended = resolve; });
}

const audioCache = new Map();

/** Native reference audio, cached so repeat drills don't refetch. */
export async function playUrl(url) {
  const ctx = await unlock();
  let buffer = audioCache.get(url);
  if (!buffer) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`no audio at ${url}`);
    buffer = await ctx.decodeAudioData(await response.arrayBuffer());
    audioCache.set(url, buffer);
  }
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.connect(ctx.destination);
  source.start();
  return new Promise((resolve) => { source.onended = resolve; });
}

export function hasCachedAudio(url) {
  return audioCache.has(url);
}
