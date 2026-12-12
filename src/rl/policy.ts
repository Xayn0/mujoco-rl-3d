import { ROBOT_META_3D, type RobotId3D } from '../types/rl3d';
import type { Rng } from './prng';

export const MIN_HIDDEN_UNITS = 4;
export const MAX_HIDDEN_UNITS = 64;
/** Minimum std used when normalizing observations. */
export const MIN_OBS_STD = 0.05;
/** Normalized observations are clipped to [-OBS_CLIP, OBS_CLIP]. */
export const OBS_CLIP = 8;
/** Raw observations beyond this magnitude are clamped before entering the running statistics. */
const RAW_OBS_LIMIT = 1e4;
/** Effective sample count assigned to externally loaded statistics so new data blends in gradually. */
const LOADED_STATS_COUNT = 200;
/** Scale applied to the final (action) layer initialisation so fresh policies move gently. */
const OUTPUT_LAYER_INIT_SCALE = 0.15;

function clampHidden(n: number): number {
  const v = Number.isFinite(n) ? Math.round(n) : MIN_HIDDEN_UNITS;
  return Math.min(MAX_HIDDEN_UNITS, Math.max(MIN_HIDDEN_UNITS, v));
}

/** Layer sizes [obsDim, h1, h2, actDim] for `robot`; hidden sizes are clamped to [4, 64]. */
export function getPolicyLayerSizes(robot: RobotId3D, hiddenLayers: [number, number]): number[] {
  const meta = ROBOT_META_3D[robot];
  return [meta.obsDim, clampHidden(hiddenLayers[0]), clampHidden(hiddenLayers[1]), meta.actDim];
}

/** Total parameter count of a dense MLP stored as [W (out x in, row-major), b (out)] per layer. */
export function computeParamCount(layerSizes: number[]): number {
  let total = 0;
  for (let l = 0; l < layerSizes.length - 1; l++) {
    total += layerSizes[l] * layerSizes[l + 1] + layerSizes[l + 1];
  }
  return total;
}

/**
 * Xavier/Glorot-normal initial weights (zero biases). The final action layer is scaled by 0.15
 * so freshly initialised robots command small, smooth torques.
 */
export function createInitialWeights(layerSizes: number[], rng: Rng): number[] {
  const weights: number[] = new Array(computeParamCount(layerSizes));
  let offset = 0;
  const layers = layerSizes.length - 1;
  for (let l = 0; l < layers; l++) {
    const inN = layerSizes[l];
    const outN = layerSizes[l + 1];
    let std = Math.sqrt(2 / (inN + outN));
    if (l === layers - 1) std *= OUTPUT_LAYER_INIT_SCALE;
    for (let i = 0; i < inN * outN; i++) weights[offset++] = rng.gaussian() * std;
    for (let i = 0; i < outN; i++) weights[offset++] = 0;
  }
  return weights;
}

function finiteArray(values: number[] | undefined): number[] | null {
  if (!Array.isArray(values) || values.length === 0) return null;
  for (let i = 0; i < values.length; i++) {
    if (typeof values[i] !== 'number' || !Number.isFinite(values[i])) return null;
  }
  return values;
}

/**
 * Welford online mean/variance tracker for observation normalization.
 * Std is clamped to >= 0.05, normalized outputs to [-8, 8], and non-finite samples are ignored.
 */
export class RunningObsStats {
  private n = 0;
  private dim = 0;
  private mean: number[] = [];
  private m2: number[] = [];

  constructor(dim = 0) {
    this.setDim(dim);
  }

  private setDim(dim: number): void {
    this.dim = Math.max(0, Math.floor(dim));
    this.n = 0;
    this.mean = new Array(this.dim).fill(0);
    this.m2 = new Array(this.dim).fill(0);
  }

  getCount(): number {
    return this.n;
  }

  getDim(): number {
    return this.dim;
  }

  /** Add one raw observation. Vectors containing NaN/Infinity are skipped entirely. */
  update(obs: number[]): void {
    if (!obs || obs.length === 0) return;
    for (let i = 0; i < obs.length; i++) {
      if (typeof obs[i] !== 'number' || !Number.isFinite(obs[i])) return;
    }
    if (this.dim === 0) this.setDim(obs.length);
    if (obs.length !== this.dim) return;
    this.n += 1;
    for (let i = 0; i < this.dim; i++) {
      const x = Math.max(-RAW_OBS_LIMIT, Math.min(RAW_OBS_LIMIT, obs[i]));
      const delta = x - this.mean[i];
      this.mean[i] += delta / this.n;
      this.m2[i] += delta * (x - this.mean[i]);
    }
  }

  updateBatch(obsList: number[][]): void {
    for (const obs of obsList) this.update(obs);
  }

  /** Normalized copy of `obs`: (x - mean) / max(std, 0.05) clipped to [-8, 8]; non-finite entries become 0. */
  normalize(obs: number[]): number[] {
    const mean = this.getMean();
    const std = this.getStd();
    const out: number[] = new Array(obs.length);
    for (let i = 0; i < obs.length; i++) {
      const x = obs[i];
      if (typeof x !== 'number' || !Number.isFinite(x)) {
        out[i] = 0;
        continue;
      }
      const m = i < mean.length ? mean[i] : 0;
      const s = i < std.length ? std[i] : 1;
      out[i] = Math.max(-OBS_CLIP, Math.min(OBS_CLIP, (x - m) / s));
    }
    return out;
  }

  /** Per-dimension mean (zeros before any data). */
  getMean(): number[] {
    return this.mean.slice();
  }

  /** Per-dimension sample std clamped to >= 0.05 (ones before two samples exist). */
  getStd(): number[] {
    const out: number[] = new Array(this.dim);
    for (let i = 0; i < this.dim; i++) {
      if (this.n < 2) {
        out[i] = 1;
        continue;
      }
      const std = Math.sqrt(Math.max(0, this.m2[i]) / (this.n - 1));
      out[i] = Number.isFinite(std) ? Math.max(MIN_OBS_STD, std) : 1;
    }
    return out;
  }

  /**
   * Seed the tracker from stored statistics. Invalid / mismatched input resets to empty.
   * Loaded stats carry a pseudo-count of 200 so subsequent updates refine rather than overwrite them.
   */
  load(mean?: number[], std?: number[]): void {
    const m = finiteArray(mean);
    const s = finiteArray(std);
    if (!m || !s || m.length !== s.length) {
      this.reset();
      return;
    }
    this.dim = m.length;
    this.n = LOADED_STATS_COUNT;
    this.mean = m.slice();
    this.m2 = s.map((v) => {
      const sd = Math.max(MIN_OBS_STD, Math.abs(v));
      return sd * sd * (LOADED_STATS_COUNT - 1);
    });
  }

  /** Forget all samples (dimension is kept). */
  reset(): void {
    this.setDim(this.dim);
  }
}

export interface PolicyForwardResult {
  actions: number[];
  hidden1: number[];
  hidden2: number[];
  normalizedObs: number[];
}

/**
 * Deterministic MLP forward pass: tanh on every hidden layer and on the action layer (outputs in [-1, 1]).
 * Non-finite observations / weights are treated as 0 so a corrupted genome can never emit NaN torques.
 */
export function forwardPolicy(
  weights: number[],
  layerSizes: number[],
  obs: number[],
  obsMean?: number[],
  obsStd?: number[],
): PolicyForwardResult {
  const inDim = layerSizes[0];
  const normalizedObs: number[] = new Array(inDim);
  const useNorm =
    Array.isArray(obsMean) && Array.isArray(obsStd) && obsMean.length >= inDim && obsStd.length >= inDim;
  for (let i = 0; i < inDim; i++) {
    let x = i < obs.length ? obs[i] : 0;
    if (typeof x !== 'number' || !Number.isFinite(x)) x = 0;
    if (useNorm) {
      const m = Number.isFinite(obsMean![i]) ? obsMean![i] : 0;
      const s = Number.isFinite(obsStd![i]) ? Math.max(MIN_OBS_STD, Math.abs(obsStd![i])) : 1;
      x = Math.max(-OBS_CLIP, Math.min(OBS_CLIP, (x - m) / s));
    }
    normalizedObs[i] = x;
  }

  const acts: number[][] = [normalizedObs];
  let offset = 0;
  for (let l = 0; l < layerSizes.length - 1; l++) {
    const inN = layerSizes[l];
    const outN = layerSizes[l + 1];
    const prev = acts[l];
    const next: number[] = new Array(outN);
    const biasBase = offset + inN * outN;
    for (let j = 0; j < outN; j++) {
      const rowBase = offset + j * inN;
      const b = weights[biasBase + j];
      let sum = typeof b === 'number' && Number.isFinite(b) ? b : 0;
      for (let i = 0; i < inN; i++) {
        const w = weights[rowBase + i];
        if (typeof w === 'number' && Number.isFinite(w)) sum += w * prev[i];
      }
      next[j] = Math.tanh(sum);
    }
    offset = biasBase + outN;
    acts.push(next);
  }

  return {
    actions: acts[acts.length - 1],
    hidden1: acts.length > 2 ? acts[1] : [],
    hidden2: acts.length > 3 ? acts[2] : [],
    normalizedObs,
  };
}
