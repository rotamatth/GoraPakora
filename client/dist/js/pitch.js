/**
 * Pitch tracking in the browser.
 *
 * This runs client-side on purpose. Tone is the core of the app, and doing the
 * f0 work here means the drill loop — hear it, say it, see your curve against
 * hers — needs no network at all. Only speech recognition and the conversation
 * turns reach the server.
 *
 * The algorithm is YIN (de Cheveigné & Kawahara 2002). It mirrors the server's
 * Praat-based pipeline closely enough that the two contours can be drawn on the
 * same axes: same 10ms hop, same short-gap interpolation, same semitone
 * normalisation, same 48-point resampling.
 */

export const CONTOUR_POINTS = 48;
export const HOP = 160;          // 10 ms at 16 kHz
export const WINDOW = 1024;      // ~3.8 periods of a 60 Hz voice
export const MAX_INTERP_GAP = 6; // frames = 60 ms, matches server

const YIN_THRESHOLD = 0.15;
const MIN_HZ = 60;
const MAX_HZ = 500;

/**
 * Fundamental frequency of one window, or 0 if unvoiced.
 */
export function yin(buffer, sampleRate, threshold = YIN_THRESHOLD) {
  const maxTau = Math.min(Math.floor(sampleRate / MIN_HZ), Math.floor(buffer.length / 2));
  const minTau = Math.max(2, Math.floor(sampleRate / MAX_HZ));
  if (maxTau <= minTau) return 0;

  // Squared difference function.
  const diff = new Float32Array(maxTau);
  for (let tau = 1; tau < maxTau; tau++) {
    let sum = 0;
    for (let i = 0; i < maxTau; i++) {
      const d = buffer[i] - buffer[i + tau];
      sum += d * d;
    }
    diff[tau] = sum;
  }

  // Cumulative mean normalised difference — this is what makes YIN robust to
  // amplitude changes, which matter because a learner's volume drifts mid-word.
  const cmnd = new Float32Array(maxTau);
  cmnd[0] = 1;
  let running = 0;
  for (let tau = 1; tau < maxTau; tau++) {
    running += diff[tau];
    cmnd[tau] = running === 0 ? 1 : (diff[tau] * tau) / running;
  }

  // First dip below threshold, walked to its local minimum.
  let tau = -1;
  for (let t = minTau; t < maxTau; t++) {
    if (cmnd[t] < threshold) {
      while (t + 1 < maxTau && cmnd[t + 1] < cmnd[t]) t++;
      tau = t;
      break;
    }
  }
  if (tau === -1) return 0;

  // Parabolic interpolation around the minimum: without it, f0 quantises to
  // integer lag, which at 16 kHz is ~4 Hz of error at speech pitches — enough
  // to blur a real tone contour.
  const x0 = tau > 1 ? tau - 1 : tau;
  const x2 = tau + 1 < maxTau ? tau + 1 : tau;
  let better = tau;
  if (x0 !== tau && x2 !== tau) {
    const s0 = cmnd[x0], s1 = cmnd[tau], s2 = cmnd[x2];
    const denom = 2 * (2 * s1 - s2 - s0);
    if (denom !== 0) better = tau + (s2 - s0) / denom;
  }

  const hz = sampleRate / better;
  return hz >= MIN_HZ && hz <= MAX_HZ ? hz : 0;
}

/**
 * Frame-by-frame f0 track. Zeros mark unvoiced frames.
 */
export function track(samples, sampleRate) {
  const out = [];
  for (let start = 0; start + WINDOW <= samples.length; start += HOP) {
    out.push(yin(samples.subarray(start, start + WINDOW), sampleRate));
  }
  return out;
}

/**
 * Bridge unvoiced stretches that sit inside one syllable.
 *
 * ਘੋੜਾ has a voiceless flap in the middle; the tone continues straight across
 * it. Treating that as a boundary would split one contour into two meaningless
 * halves.
 */
export function interpolateGaps(f0, maxGap = MAX_INTERP_GAP) {
  const out = f0.slice();
  const voiced = out.map((v) => v > 0);
  const first = voiced.indexOf(true);
  const last = voiced.lastIndexOf(true);
  if (first === -1) return out;

  let gapStart = null;
  for (let i = first; i <= last; i++) {
    if (voiced[i]) {
      if (gapStart !== null && i - gapStart <= maxGap) {
        const a = out[gapStart - 1], b = out[i];
        const steps = i - gapStart + 1;
        for (let k = gapStart; k < i; k++) {
          out[k] = a + ((b - a) * (k - gapStart + 1)) / steps;
        }
      }
      gapStart = null;
    } else if (gapStart === null) {
      gapStart = i;
    }
  }
  return out;
}

export function resample(values, n = CONTOUR_POINTS) {
  if (values.length === 0) return new Array(n).fill(0);
  if (values.length === 1) return new Array(n).fill(values[0]);

  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const pos = (i / (n - 1)) * (values.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, values.length - 1);
    out[i] = values[lo] + (values[hi] - values[lo]) * (pos - lo);
  }
  return out;
}

/**
 * Audio in, normalised contour out.
 *
 * `medianHz` should be the speaker's own calibrated median. Semitones relative
 * to it are what make a male learner and a female native speaker directly
 * comparable — the octave between them cancels, the shape survives.
 */
export function contour(samples, sampleRate, medianHz = null) {
  const raw = interpolateGaps(track(samples, sampleRate));
  const voicedIdx = raw.map((v, i) => (v > 0 ? i : -1)).filter((i) => i >= 0);

  if (voicedIdx.length < 3) {
    return { values: new Array(CONTOUR_POINTS).fill(0), voicedFraction: 0, medianHz: 0, ok: false };
  }

  const segment = raw.slice(voicedIdx[0], voicedIdx[voicedIdx.length - 1] + 1).filter((v) => v > 0);
  const sorted = [...segment].sort((a, b) => a - b);
  const median = medianHz || sorted[Math.floor(sorted.length / 2)];

  const semitones = segment.map((hz) => 12 * Math.log2(hz / median));
  return {
    values: resample(semitones),
    voicedFraction: voicedIdx.length / Math.max(raw.length, 1),
    medianHz: median,
    ok: true,
  };
}

/**
 * Mean per-step DTW distance in semitones.
 *
 * DTW rather than pointwise, so speaking slower than the reference costs
 * nothing — only the pitch shape is being judged here. Timing is measured
 * separately, on the server.
 */
export function dtwDistance(a, b) {
  const n = a.length, m = b.length;
  const INF = Infinity;
  let prev = new Float64Array(m + 1).fill(INF);
  let curr = new Float64Array(m + 1);
  const steps = new Int32Array((n + 1) * (m + 1));
  prev[0] = 0;

  for (let i = 1; i <= n; i++) {
    curr[0] = INF;
    for (let j = 1; j <= m; j++) {
      const cost = Math.abs(a[i - 1] - b[j - 1]);
      const best = Math.min(prev[j], curr[j - 1], prev[j - 1]);
      curr[j] = cost + best;
      steps[i * (m + 1) + j] = 1 + (best === prev[j - 1] ? steps[(i - 1) * (m + 1) + j - 1]
        : best === prev[j] ? steps[(i - 1) * (m + 1) + j]
        : steps[i * (m + 1) + j - 1]);
    }
    [prev, curr] = [curr, prev];
  }

  const pathLen = steps[n * (m + 1) + m] || Math.max(n, m);
  return prev[m] / pathLen;
}

/** Same decay constant as the server, so client and server scores agree. */
export function scoreAgainst(learner, reference) {
  return Math.round(100 * Math.exp(-dtwDistance(learner, reference) / 3.0));
}

/**
 * Heuristic shape read, for when no native reference exists yet.
 *
 * Low tone is fall-rise or plain rise; high tone falls. Endpoint difference
 * alone is not enough to separate them: a fall-rise that starts high ends up
 * with a small net change and reads as level. So low tone is detected by the
 * depth of its trough relative to both ends, with net rise as a second route
 * for contours that simply rise from a low start.
 */
export function classify(values) {
  const range = Math.max(...values) - Math.min(...values);
  if (range < 1.5) return { tone: "level", confidence: 0.6 };

  const n = values.length;
  const third = Math.floor(n / 3);
  const head = values.slice(0, third).reduce((a, b) => a + b, 0) / third;
  const tail = values.slice(-third).reduce((a, b) => a + b, 0) / third;
  const troughValue = Math.min(...values);
  const troughAt = values.indexOf(troughValue) / n;
  const net = tail - head;

  // How far the contour sags below its own endpoints.
  const dip = Math.min(head, tail) - troughValue;
  const dips = dip > 1.2 && troughAt > 0.15 && troughAt < 0.85;

  if (dips || net > 1.0) {
    return { tone: "low", confidence: Math.min(1, Math.max(dip, net) / 4) };
  }
  if (net < -1.0) return { tone: "high", confidence: Math.min(1, -net / 4) };
  return { tone: "level", confidence: 0.5 };
}

/**
 * Canonical shape of each tone, in semitones relative to the speaker's median.
 *
 * The app cannot show a learner the contour they are aiming for until a native
 * speaker has recorded the phrase, and until then the only guidance is the
 * words "dips then rises" — which is a description of a picture, not a picture.
 * These are that picture: a schematic of the target, drawn as a ghost line
 * behind your own curve so the shape is visible before you open your mouth.
 *
 * They are teaching aids, never an answer key. Scoring only ever runs against
 * a real recording; `targetContour` exists so the canvas has something to say
 * when `reference_contour` is null.
 *
 * Knots are read off the three-way contrast the whole app is built around:
 * level drifts gently down (natural declination), high starts raised and
 * falls, low sags below the baseline and recovers past where it started.
 */
const TARGET_KNOTS = {
  level: [0.6, 0.4, 0.2, 0.0, -0.2, -0.4],
  low: [-0.2, -1.9, -3.2, -3.4, -1.3, 1.7],
  high: [2.6, 2.9, 1.7, -0.5, -2.3, -3.0],
};

/** Three-point moving average — turns the knots into something curve-shaped. */
function smooth(values, passes = 2) {
  let out = values.slice();
  for (let p = 0; p < passes; p++) {
    const next = out.slice();
    for (let i = 1; i < out.length - 1; i++) {
      next[i] = (out[i - 1] + 2 * out[i] + out[i + 1]) / 4;
    }
    out = next;
  }
  return out;
}

export function targetContour(tone) {
  return smooth(resample(TARGET_KNOTS[tone] || TARGET_KNOTS.level, CONTOUR_POINTS), 3);
}
