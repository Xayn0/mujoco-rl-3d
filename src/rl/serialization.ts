import {
  ROBOT_META_3D,
  type Algorithm3DId,
  type PolicyGenome3D,
  type RL3DConfig,
  type RobotId3D,
  type Terrain3DId,
} from '../types/rl3d';
import { MAX_HIDDEN_UNITS, MIN_HIDDEN_UNITS, computeParamCount } from './policy';

export const POLICY_FORMAT_3D = 'mujoco-rl3d-policy-v1';

const ROBOTS: RobotId3D[] = ['ant3d', 'quadruped3d', 'humanoid3d'];
const ALGORITHMS: Algorithm3DId[] = ['ars', 'sep-cma-es', 'openai-es'];
const TERRAINS: Terrain3DId[] = ['flat', 'bumps', 'blocks', 'ramps', 'slalom'];

/** Hard caps that keep a hostile file from allocating absurd arrays. */
const MAX_JSON_CHARS = 16_000_000;
const MAX_PARAMS = 100_000;
const MAX_LAYER_UNITS = 256;
const MAX_SCORE_MAGNITUDE = 1e9;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function finiteNumberArray(v: unknown, maxLen: number): number[] | null {
  if (!Array.isArray(v) || v.length > maxLen) return null;
  const out: number[] = new Array(v.length);
  for (let i = 0; i < v.length; i++) {
    if (!isFiniteNumber(v[i])) return null;
    out[i] = v[i];
  }
  return out;
}

function safeScore(v: unknown): number {
  return isFiniteNumber(v) ? clamp(v, -MAX_SCORE_MAGNITUDE, MAX_SCORE_MAGNITUDE) : 0;
}

/**
 * Clamp the numeric / enum fields of a (possibly untrusted) partial config to their legal ranges.
 * Fields that are missing or of the wrong type are omitted from the result.
 */
export function sanitizeRL3DConfigPatch(raw: Partial<Record<keyof RL3DConfig, unknown>>): Partial<RL3DConfig> {
  const out: Partial<RL3DConfig> = {};
  if (typeof raw.robot === 'string' && (ROBOTS as string[]).includes(raw.robot)) out.robot = raw.robot as RobotId3D;
  if (typeof raw.algorithm === 'string' && (ALGORITHMS as string[]).includes(raw.algorithm)) {
    out.algorithm = raw.algorithm as Algorithm3DId;
  }
  if (typeof raw.terrain === 'string' && (TERRAINS as string[]).includes(raw.terrain)) {
    out.terrain = raw.terrain as Terrain3DId;
  }
  if (isFiniteNumber(raw.gravity)) out.gravity = clamp(raw.gravity, 0.5, 25);
  if (isFiniteNumber(raw.populationSize)) out.populationSize = clamp(Math.round(raw.populationSize), 4, 64);
  if (isFiniteNumber(raw.eliteFraction)) out.eliteFraction = clamp(raw.eliteFraction, 0.1, 0.9);
  if (isFiniteNumber(raw.sigma)) out.sigma = clamp(raw.sigma, 0.005, 1);
  if (isFiniteNumber(raw.learningRate)) out.learningRate = clamp(raw.learningRate, 0.0005, 1);
  if (isFiniteNumber(raw.episodeSeconds)) out.episodeSeconds = clamp(raw.episodeSeconds, 2, 20);
  if (isFiniteNumber(raw.seed)) out.seed = Math.floor(raw.seed) >>> 0;
  if (Array.isArray(raw.hiddenLayers) && raw.hiddenLayers.length === 2) {
    const [a, b] = raw.hiddenLayers as unknown[];
    if (isFiniteNumber(a) && isFiniteNumber(b)) {
      out.hiddenLayers = [
        clamp(Math.round(a), MIN_HIDDEN_UNITS, MAX_HIDDEN_UNITS),
        clamp(Math.round(b), MIN_HIDDEN_UNITS, MAX_HIDDEN_UNITS),
      ];
    }
  }
  return out;
}

/**
 * Serialize a genome plus its training config. The genome is authoritative for everything it
 * describes itself (hidden layer widths come from `genome.layerSizes`, not `config.hiddenLayers`).
 */
export function exportPolicyJson(genome: PolicyGenome3D, config: RL3DConfig): string {
  const num = (v: number): number => (Number.isFinite(v) ? v : 0);
  const hiddenLayers: [number, number] =
    genome.layerSizes.length === 4 ? [genome.layerSizes[1], genome.layerSizes[2]] : config.hiddenLayers;

  const genomeOut: Record<string, unknown> = {
    id: genome.id,
    weights: genome.weights.map(num),
    layerSizes: genome.layerSizes.slice(),
    iteration: genome.iteration,
    returnScore: num(genome.returnScore),
    distance: num(genome.distance),
    meanSpeed: num(genome.meanSpeed),
    survivedSeconds: num(genome.survivedSeconds),
  };
  if (genome.obsMean) genomeOut.obsMean = genome.obsMean.map(num);
  if (genome.obsStd) genomeOut.obsStd = genome.obsStd.map(num);

  return JSON.stringify({
    format: POLICY_FORMAT_3D,
    genome: genomeOut,
    config: {
      robot: config.robot,
      algorithm: config.algorithm,
      terrain: config.terrain,
      gravity: config.gravity,
      populationSize: config.populationSize,
      eliteFraction: config.eliteFraction,
      sigma: config.sigma,
      learningRate: config.learningRate,
      hiddenLayers,
      episodeSeconds: config.episodeSeconds,
      seed: config.seed,
    },
  });
}

/**
 * Parse and strictly validate a policy file. Returns null for any malformed, inconsistent or hostile
 * input; otherwise returns the genome and a config patch whose numerics are clamped to legal ranges.
 */
export function importPolicyJson(json: string): { genome: PolicyGenome3D; configPatch: Partial<RL3DConfig> } | null {
  if (typeof json !== 'string' || json.length === 0 || json.length > MAX_JSON_CHARS) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch {
    return null;
  }
  if (!isRecord(parsed) || parsed.format !== POLICY_FORMAT_3D || !isRecord(parsed.genome)) return null;
  const g = parsed.genome;

  const layerSizes = finiteNumberArray(g.layerSizes, 4);
  if (!layerSizes || layerSizes.length !== 4) return null;
  for (const n of layerSizes) {
    if (!Number.isInteger(n) || n < 1 || n > MAX_LAYER_UNITS) return null;
  }
  for (const h of [layerSizes[1], layerSizes[2]]) {
    if (h < MIN_HIDDEN_UNITS || h > MAX_HIDDEN_UNITS) return null;
  }
  const dimsMatchRobot = (id: RobotId3D): boolean =>
    ROBOT_META_3D[id].obsDim === layerSizes[0] && ROBOT_META_3D[id].actDim === layerSizes[3];
  if (!ROBOTS.some(dimsMatchRobot)) return null;

  const paramCount = computeParamCount(layerSizes);
  if (paramCount > MAX_PARAMS) return null;
  const weights = finiteNumberArray(g.weights, MAX_PARAMS);
  if (!weights || weights.length !== paramCount) return null;

  let obsMean: number[] | undefined;
  let obsStd: number[] | undefined;
  if (g.obsMean !== undefined || g.obsStd !== undefined) {
    const m = finiteNumberArray(g.obsMean, MAX_LAYER_UNITS);
    const s = finiteNumberArray(g.obsStd, MAX_LAYER_UNITS);
    if (!m || !s || m.length !== layerSizes[0] || s.length !== layerSizes[0]) return null;
    obsMean = m;
    obsStd = s;
  }

  const configIn = isRecord(parsed.config) ? parsed.config : {};
  const configPatch = sanitizeRL3DConfigPatch(configIn as Partial<Record<keyof RL3DConfig, unknown>>);
  if (configPatch.robot !== undefined && !dimsMatchRobot(configPatch.robot)) return null;
  if (configPatch.robot === undefined) {
    const matching = ROBOTS.filter(dimsMatchRobot);
    if (matching.length === 1) {
      configPatch.robot = matching[0];
    }
  }
  configPatch.hiddenLayers = [layerSizes[1], layerSizes[2]];

  const genome: PolicyGenome3D = {
    id: typeof g.id === 'string' && g.id.length > 0 ? g.id.slice(0, 80) : 'imported-policy',
    weights,
    layerSizes,
    iteration: isFiniteNumber(g.iteration) ? Math.max(0, Math.floor(clamp(g.iteration, 0, 1e9))) : 0,
    returnScore: safeScore(g.returnScore),
    distance: safeScore(g.distance),
    meanSpeed: safeScore(g.meanSpeed),
    survivedSeconds: safeScore(g.survivedSeconds),
  };
  if (obsMean && obsStd) {
    genome.obsMean = obsMean;
    genome.obsStd = obsStd;
  }
  return { genome, configPatch };
}
