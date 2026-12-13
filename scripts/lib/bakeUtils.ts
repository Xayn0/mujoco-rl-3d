/**
 * Helpers shared by the headless MuJoCo scripts (preset baking and benchmarking).
 */
import { createRng } from '../../src/rl/prng';
import { evaluateGenomeHeadless } from '../../src/sim/evaluator';
import type { MujocoRobotEnv } from '../../src/sim/mujocoEnv';
import type { PolicyGenome3D, RL3DConfig } from '../../src/types/rl3d';

/** Reads `--name=value` (or bare `--name`, returned as "true") from the process arguments. */
export function cliFlag(name: string, argv: readonly string[] = process.argv.slice(2)): string | undefined {
  const hit = argv.find((a) => a === `--${name}` || a.startsWith(`--${name}=`));
  if (!hit) return undefined;
  const eq = hit.indexOf('=');
  return eq < 0 ? 'true' : hit.slice(eq + 1);
}

/** Rounds to 4 decimals (the precision baked into the preset JSON), normalizing -0 to 0. */
export const r4 = (v: number): number => {
  const r = Math.round(v * 1e4) / 1e4;
  return Object.is(r, -0) ? 0 : r;
};

export function roundGenome(g: PolicyGenome3D): PolicyGenome3D {
  return {
    ...g,
    weights: g.weights.map(r4),
    layerSizes: g.layerSizes.slice(),
    obsMean: g.obsMean?.map(r4),
    obsStd: g.obsStd?.map(r4),
  };
}

/** Re-evaluates rounded weights; stats on the returned genome are exactly what the tests will measure. */
export function finalizeGenome(env: MujocoRobotEnv, g: PolicyGenome3D, config: RL3DConfig): PolicyGenome3D {
  const rg = roundGenome(g);
  const res = evaluateGenomeHeadless(env, rg, config);
  return {
    ...rg,
    returnScore: r4(res.returnScore),
    distance: r4(res.distance),
    meanSpeed: r4(res.meanSpeed),
    survivedSeconds: r4(res.survivedSeconds),
  };
}

const JITTER_TRIALS = 3;
const JITTER_STD = 1e-4;

/**
 * Worst-case distance over the rounded genome plus three tiny weight-jitter replays, or -Infinity if
 * any replay falls before `minSurvived` seconds. Guards against champions that only work by luck.
 */
export function robustScore(env: MujocoRobotEnv, g: PolicyGenome3D, config: RL3DConfig, minSurvived: number): number {
  const rg = roundGenome(g);
  let worst = Infinity;
  const rng = createRng(0x5eed).fork(g.iteration);
  for (let t = 0; t <= JITTER_TRIALS; t++) {
    const trial = t === 0 ? rg : { ...rg, weights: rg.weights.map((w) => w + JITTER_STD * rng.gaussian()) };
    const res = evaluateGenomeHeadless(env, trial, config);
    if (res.survivedSeconds < minSurvived) return -Infinity;
    worst = Math.min(worst, res.distance);
  }
  return worst;
}

/** Distinct champions (by identity) from `history`, starting at `fromIndex`. */
export function distinctChampions(history: ReadonlyArray<{ champion: PolicyGenome3D }>, fromIndex: number): PolicyGenome3D[] {
  const seen = new Set<PolicyGenome3D>();
  const out: PolicyGenome3D[] = [];
  for (const h of history.slice(fromIndex)) {
    if (!seen.has(h.champion)) {
      seen.add(h.champion);
      out.push(h.champion);
    }
  }
  return out;
}
