/**
 * Deterministic seeded PRNG (mulberry32) with Gaussian sampling and reproducible forking.
 * All stochastic behaviour in the trainers flows through this module so that a given
 * (config, seed, evaluator) triple replays bit-for-bit identically.
 */

export interface Rng {
  /** Seed this generator (or fork) was created with, as an unsigned 32-bit integer. */
  readonly seed: number;
  /** Uniform sample in [0, 1). */
  next(): number;
  /** Standard normal sample N(0, 1) via Box-Muller. */
  gaussian(): number;
  /** Uniform sample in [min, max). */
  range(min: number, max: number): number;
  /** Independent, deterministic child stream derived from this seed and `salt` (does not consume state). */
  fork(salt: number): Rng;
}

/** 32-bit avalanche mix (murmur3 finalizer) of two integers. */
function mixSeed(a: number, b: number): number {
  let h = (a ^ Math.imul(b | 0, 0x9e3779b1)) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

export function createRng(seed: number): Rng {
  const seed32 = (Number.isFinite(seed) ? Math.floor(seed) : 0) >>> 0;
  let state = seed32;
  let spare: number | null = null;

  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const gaussian = (): number => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    let u1 = next();
    while (u1 <= 1e-12) u1 = next();
    const u2 = next();
    const mag = Math.sqrt(-2 * Math.log(u1));
    spare = mag * Math.sin(2 * Math.PI * u2);
    return mag * Math.cos(2 * Math.PI * u2);
  };

  const range = (min: number, max: number): number => min + (max - min) * next();

  const fork = (salt: number): Rng => createRng(mixSeed(seed32, Number.isFinite(salt) ? Math.floor(salt) : 0));

  return { seed: seed32, next, gaussian, range, fork };
}
