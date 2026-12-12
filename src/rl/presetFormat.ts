/**
 * On-disk format of the baked policy presets in `src/rl/data/*.json`.
 *
 * The JSON files are written by `scripts/train-mujoco-presets.ts` and `scripts/bake-algo-presets.ts`
 * and decoded (with validation) at module load by `presets.ts` / `algoPresets.ts`. Genomes are stored
 * once under a key and referenced by that key from milestones and history rows, so the decoded presets
 * share genome objects exactly like the trainer's in-memory history does.
 */
import type {
  Algorithm3DId,
  IterationStats3D,
  PolicyGenome3D,
  RL3DConfig,
  RobotId3D,
  TrainedPreset3D,
} from '../types/rl3d';

export const TRAINED_PRESETS_FORMAT = 'mujoco-rl3d-trained-presets-v1';
export const ARENA_PRESETS_FORMAT = 'mujoco-rl3d-arena-presets-v1';

export const PRESET_ROBOTS: readonly RobotId3D[] = ['ant3d', 'quadruped3d', 'humanoid3d'];

/** Algorithms with their own baked arena champion (Sep-CMA-ES reuses the trained preset champion). */
export type BakedArenaAlgorithm = Exclude<Algorithm3DId, 'sep-cma-es'>;
export const BAKED_ARENA_ALGORITHMS: readonly BakedArenaAlgorithm[] = ['ars', 'openai-es'];

/** `[iteration, bestReturn, meanReturn, bestDistance, meanSpeed, sigma, elapsedPhysicsSteps, genomeKey]` */
export type HistoryRow = [number, number, number, number, number, number, number, string];

export interface TrainedPresetRecord {
  robot: RobotId3D;
  label: string;
  /** Training iterations the run lasted (the champion may come from an earlier iteration). */
  iterations: number;
  config: Partial<RL3DConfig>;
  genomes: Record<string, PolicyGenome3D>;
  baseline: string;
  champion: string;
  /** `[iteration, genomeKey]` */
  milestones: Array<[number, string]>;
  history: HistoryRow[];
}

export interface TrainedPresetsFile {
  format: typeof TRAINED_PRESETS_FORMAT;
  generator: string;
  description: string;
  presets: Record<RobotId3D, TrainedPresetRecord>;
}

export interface ArenaPresetRecord {
  seed: number;
  sigma: number;
  learningRate: number;
  iterations: number;
  genome: PolicyGenome3D;
}

export interface ArenaPresetsFile {
  format: typeof ARENA_PRESETS_FORMAT;
  generator: string;
  description: string;
  presets: Record<RobotId3D, Record<BakedArenaAlgorithm, ArenaPresetRecord>>;
}

// ------------------------------------------------------------------ validation helpers

type Json = unknown;

function fail(path: string, expected: string): never {
  throw new Error(`Invalid preset data at ${path}: expected ${expected}`);
}

function record(v: Json, path: string): Record<string, Json> {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) fail(path, 'an object');
  return v as Record<string, Json>;
}

function finite(v: Json, path: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) fail(path, 'a finite number');
  return v;
}

function text(v: Json, path: string): string {
  if (typeof v !== 'string') fail(path, 'a string');
  return v;
}

function list(v: Json, path: string): Json[] {
  if (!Array.isArray(v)) fail(path, 'an array');
  return v;
}

function numbers(v: Json, path: string): number[] {
  return list(v, path).map((x, i) => finite(x, `${path}[${i}]`));
}

function robotId(v: Json, path: string): RobotId3D {
  const s = text(v, path);
  if (!(PRESET_ROBOTS as readonly string[]).includes(s)) fail(path, `one of ${PRESET_ROBOTS.join(', ')}`);
  return s as RobotId3D;
}

/** Validates a serialized genome; `obsMean` / `obsStd` stay exactly as stored (possibly empty arrays). */
export function decodeGenome(raw: Json, path: string): PolicyGenome3D {
  const g = record(raw, path);
  const layerSizes = numbers(g.layerSizes, `${path}.layerSizes`);
  const weights = numbers(g.weights, `${path}.weights`);
  let expected = 0;
  for (let l = 0; l + 1 < layerSizes.length; l++) expected += layerSizes[l] * layerSizes[l + 1] + layerSizes[l + 1];
  if (weights.length !== expected) fail(`${path}.weights`, `${expected} weights for layers ${layerSizes.join('-')}`);
  return {
    id: text(g.id, `${path}.id`),
    weights,
    layerSizes,
    ...(g.obsMean !== undefined && { obsMean: numbers(g.obsMean, `${path}.obsMean`) }),
    ...(g.obsStd !== undefined && { obsStd: numbers(g.obsStd, `${path}.obsStd`) }),
    iteration: finite(g.iteration, `${path}.iteration`),
    returnScore: finite(g.returnScore, `${path}.returnScore`),
    distance: finite(g.distance, `${path}.distance`),
    meanSpeed: finite(g.meanSpeed, `${path}.meanSpeed`),
    survivedSeconds: finite(g.survivedSeconds, `${path}.survivedSeconds`),
  };
}

function decodeTrainedPreset(raw: Json, expectedRobot: RobotId3D, path: string): TrainedPreset3D {
  const r = record(raw, path);
  const robot = robotId(r.robot, `${path}.robot`);
  if (robot !== expectedRobot) fail(`${path}.robot`, `"${expectedRobot}"`);

  const genomes = new Map<string, PolicyGenome3D>();
  for (const [key, value] of Object.entries(record(r.genomes, `${path}.genomes`))) {
    genomes.set(key, decodeGenome(value, `${path}.genomes.${key}`));
  }
  const ref = (v: Json, p: string): PolicyGenome3D => {
    const key = text(v, p);
    const genome = genomes.get(key);
    if (!genome) fail(p, `a key of ${path}.genomes`);
    return genome;
  };

  const history: IterationStats3D[] = list(r.history, `${path}.history`).map((rowRaw, i) => {
    const p = `${path}.history[${i}]`;
    const row = list(rowRaw, p);
    if (row.length !== 8) fail(p, 'an 8-element row');
    return {
      iteration: finite(row[0], `${p}[0]`),
      bestReturn: finite(row[1], `${p}[1]`),
      meanReturn: finite(row[2], `${p}[2]`),
      bestDistance: finite(row[3], `${p}[3]`),
      meanSpeed: finite(row[4], `${p}[4]`),
      sigma: finite(row[5], `${p}[5]`),
      elapsedPhysicsSteps: finite(row[6], `${p}[6]`),
      champion: ref(row[7], `${p}[7]`),
    };
  });

  const milestones = list(r.milestones, `${path}.milestones`).map((mRaw, i) => {
    const p = `${path}.milestones[${i}]`;
    const m = list(mRaw, p);
    if (m.length !== 2) fail(p, 'an [iteration, genomeKey] pair');
    return { iteration: finite(m[0], `${p}[0]`), genome: ref(m[1], `${p}[1]`) };
  });

  return {
    robot,
    label: text(r.label, `${path}.label`),
    // Config fields are re-sanitized by every consumer (trainer / worker); only the shape is checked here.
    config: record(r.config, `${path}.config`) as Partial<RL3DConfig>,
    baseline: ref(r.baseline, `${path}.baseline`),
    champion: ref(r.champion, `${path}.champion`),
    history,
    milestones,
  };
}

/** Decodes and validates `trained-presets.json`. Throws a descriptive Error on malformed data. */
export function decodeTrainedPresets(raw: Json): Record<RobotId3D, TrainedPreset3D> {
  const file = record(raw, '$');
  if (file.format !== TRAINED_PRESETS_FORMAT) fail('$.format', `"${TRAINED_PRESETS_FORMAT}"`);
  const presets = record(file.presets, '$.presets');
  const out = {} as Record<RobotId3D, TrainedPreset3D>;
  for (const robot of PRESET_ROBOTS) out[robot] = decodeTrainedPreset(presets[robot], robot, `$.presets.${robot}`);
  return out;
}

/** Decodes and validates `arena-presets.json` into one genome per robot and baked algorithm. */
export function decodeArenaPresets(raw: Json): Record<RobotId3D, Record<BakedArenaAlgorithm, PolicyGenome3D>> {
  const file = record(raw, '$');
  if (file.format !== ARENA_PRESETS_FORMAT) fail('$.format', `"${ARENA_PRESETS_FORMAT}"`);
  const presets = record(file.presets, '$.presets');
  const out = {} as Record<RobotId3D, Record<BakedArenaAlgorithm, PolicyGenome3D>>;
  for (const robot of PRESET_ROBOTS) {
    const byAlgo = record(presets[robot], `$.presets.${robot}`);
    const genomes = {} as Record<BakedArenaAlgorithm, PolicyGenome3D>;
    for (const algo of BAKED_ARENA_ALGORITHMS) {
      const p = `$.presets.${robot}.${algo}`;
      genomes[algo] = decodeGenome(record(byAlgo[algo], p).genome, `${p}.genome`);
    }
    out[robot] = genomes;
  }
  return out;
}

// ------------------------------------------------------------------ encoding (used by the bake scripts)

/** Canonical key order; missing observation statistics are written as empty arrays. */
export function encodeGenome(g: PolicyGenome3D): PolicyGenome3D {
  return {
    id: g.id,
    weights: g.weights,
    layerSizes: g.layerSizes,
    obsMean: g.obsMean ?? [],
    obsStd: g.obsStd ?? [],
    iteration: g.iteration,
    returnScore: g.returnScore,
    distance: g.distance,
    meanSpeed: g.meanSpeed,
    survivedSeconds: g.survivedSeconds,
  };
}

/**
 * Converts an in-memory preset into its JSON record. Genome keys are assigned by object identity:
 * `baseline`, `champion`, then `it<N>` for the remaining milestones; any other genome a history row points to
 * gets `h<N>` (N = the row's iteration).
 */
export function encodeTrainedPreset(preset: TrainedPreset3D, iterations: number): TrainedPresetRecord {
  const keyOf = new Map<PolicyGenome3D, string>();
  const genomes: Record<string, PolicyGenome3D> = {};
  const assign = (genome: PolicyGenome3D, key: string): string => {
    const known = keyOf.get(genome);
    if (known) return known;
    if (key in genomes) throw new Error(`duplicate preset genome key "${key}"`);
    keyOf.set(genome, key);
    genomes[key] = encodeGenome(genome);
    return key;
  };
  assign(preset.baseline, 'baseline');
  assign(preset.champion, 'champion');
  const milestones = preset.milestones.map((m): [number, string] => [m.iteration, assign(m.genome, `it${m.iteration}`)]);
  const history = preset.history.map((h): HistoryRow => [
    h.iteration,
    h.bestReturn,
    h.meanReturn,
    h.bestDistance,
    h.meanSpeed,
    h.sigma,
    h.elapsedPhysicsSteps,
    assign(h.champion, `h${h.iteration}`),
  ]);
  return {
    robot: preset.robot,
    label: preset.label,
    iterations,
    config: preset.config,
    genomes,
    baseline: keyOf.get(preset.baseline)!,
    champion: keyOf.get(preset.champion)!,
    milestones,
    history,
  };
}

/**
 * Pretty-prints preset data: 2-space indented objects, but every array of plain values (weights,
 * observation stats, history rows) on a single line so the files stay compact and diffable.
 */
export function formatPresetJson(value: unknown): string {
  const pretty = JSON.stringify(value, null, 2);
  return `${pretty.replace(/\[\n\s+([^[\]{}]*?)\n\s*\]/g, (_m, inner: string) => `[${inner.split(/,\n\s+/).join(',')}]`)}\n`;
}
