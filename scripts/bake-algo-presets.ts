/**
 * Bakes REAL MuJoCo 4.1.0 champions for the 3-Algorithm Arena into src/rl/algoPresets.ts.
 *
 *   npx vite-node scripts/bake-algo-presets.ts -- --robots=quadruped3d --algos=ars --no-write
 *   npx vite-node scripts/bake-algo-presets.ts -- --robots=ant3d --algos=openai-es --seeds=7,11 --iters=200 --no-write
 *   npx vite-node scripts/bake-algo-presets.ts -- --assemble          (write algoPresets.ts from cache)
 *
 * Sep-CMA-ES is never retrained: the arena reuses TRAINED_PRESETS_3D[robot].champion. ARS and OpenAI ES
 * are trained with the real RL3DTrainer + MujocoRobotEnv on flat terrain (8 s episodes, g = 9.81); every
 * candidate is rounded to 4 decimals, re-evaluated, and must survive jittered replays before it is kept.
 * Results are cached per robot/algorithm in node_modules/.cache/mujoco-rl3d-algo-presets/ and a new run
 * only replaces the cache when it beats the cached champion, so seeds can be swept in parallel processes.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRng } from '../src/rl/prng';
import { RL3DTrainer } from '../src/rl/trainers';
import { evaluateGenomeHeadless } from '../src/sim/evaluator';
import { CONTROL_DT, MujocoRobotEnv } from '../src/sim/mujocoEnv';
import {
  DEFAULT_RL3D_CONFIG,
  type Algorithm3DId,
  type PolicyGenome3D,
  type RL3DConfig,
  type RobotId3D,
} from '../src/types/rl3d';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const CACHE_DIR = join(ROOT, 'node_modules', '.cache', 'mujoco-rl3d-algo-presets');
const OUT_PATH = join(ROOT, 'src', 'rl', 'algoPresets.ts');
const ROBOTS: RobotId3D[] = ['ant3d', 'quadruped3d', 'humanoid3d'];
const BAKED_ALGOS: Algorithm3DId[] = ['ars', 'openai-es'];

/** Minimum baked distances; mirrored in src/rl/__tests__/algoPresets.test.ts. */
const TARGETS: Record<RobotId3D, Partial<Record<Algorithm3DId, number>>> = {
  quadruped3d: { ars: 8, 'openai-es': 3 },
  ant3d: { ars: 8, 'openai-es': 3 },
  humanoid3d: { ars: 3, 'openai-es': 1.5 },
};
const MIN_SURVIVED: Record<RobotId3D, number> = { ant3d: 7.9, quadruped3d: 7.9, humanoid3d: 7.5 };
const JITTER_TRIALS = 3;
const JITTER_STD = 1e-4;

// ------------------------------------------------------------------ CLI

const argv = process.argv.slice(2);
const flag = (name: string): string | undefined => {
  const hit = argv.find((a) => a === `--${name}` || a.startsWith(`--${name}=`));
  if (!hit) return undefined;
  const eq = hit.indexOf('=');
  return eq < 0 ? 'true' : hit.slice(eq + 1);
};
const robots = (flag('robots')?.split(',') ?? ROBOTS) as RobotId3D[];
const algos = (flag('algos')?.split(',') ?? BAKED_ALGOS) as Algorithm3DId[];
const iters = Number(flag('iters') ?? 150);
const seeds = (flag('seeds')?.split(',') ?? [String(DEFAULT_RL3D_CONFIG.seed)]).map(Number);
const sigmaOverride = flag('sigma') !== undefined ? Number(flag('sigma')) : undefined;
const lrOverride = flag('lr') !== undefined ? Number(flag('lr')) : undefined;
const assembleOnly = flag('assemble') === 'true';
const write = flag('no-write') !== 'true';

// ------------------------------------------------------------------ helpers

const r4 = (v: number): number => {
  const r = Math.round(v * 1e4) / 1e4;
  return Object.is(r, -0) ? 0 : r;
};

function roundGenome(g: PolicyGenome3D): PolicyGenome3D {
  return {
    ...g,
    weights: g.weights.map(r4),
    layerSizes: g.layerSizes.slice(),
    obsMean: g.obsMean?.map(r4),
    obsStd: g.obsStd?.map(r4),
  };
}

function finalizeGenome(env: MujocoRobotEnv, g: PolicyGenome3D, config: RL3DConfig): PolicyGenome3D {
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

function robustScore(env: MujocoRobotEnv, g: PolicyGenome3D, config: RL3DConfig, minSurvived: number): number {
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

interface CachedAlgo {
  robot: RobotId3D;
  algorithm: Algorithm3DId;
  seed: number;
  sigma: number;
  learningRate: number;
  iterations: number;
  champion: PolicyGenome3D;
  robustDistance: number;
  trainSeconds: number;
}

const cachePath = (robot: RobotId3D, algorithm: Algorithm3DId): string => join(CACHE_DIR, `${robot}-${algorithm}.json`);

function readCache(robot: RobotId3D, algorithm: Algorithm3DId): CachedAlgo | null {
  const p = cachePath(robot, algorithm);
  return existsSync(p) ? (JSON.parse(readFileSync(p, 'utf8')) as CachedAlgo) : null;
}

async function trainOne(robot: RobotId3D, algorithm: Algorithm3DId, seed: number): Promise<CachedAlgo> {
  const config: RL3DConfig = {
    ...DEFAULT_RL3D_CONFIG,
    robot,
    algorithm,
    terrain: 'flat',
    gravity: 9.81,
    episodeSeconds: 8,
    seed,
    sigma: sigmaOverride ?? DEFAULT_RL3D_CONFIG.sigma,
    learningRate: lrOverride ?? DEFAULT_RL3D_CONFIG.learningRate,
  };
  const env = await MujocoRobotEnv.create(config);
  try {
    const trainer = new RL3DTrainer(config);
    const evaluator = (g: PolicyGenome3D, c: RL3DConfig, onObs?: (o: number[]) => void) =>
      evaluateGenomeHeadless(env, g, c, onObs);
    const t0 = performance.now();
    for (let i = 1; i <= iters; i++) {
      const st = trainer.stepIteration(evaluator);
      if (i === 1 || i % 25 === 0) {
        console.log(
          `[${robot}/${algorithm}/s${seed}] it${i} best=${st.bestReturn.toFixed(1)} champ d=${st.champion.distance.toFixed(2)}m surv=${st.champion.survivedSeconds.toFixed(2)}s`,
        );
      }
    }
    const trainSeconds = (performance.now() - t0) / 1000;
    const history = trainer.getHistory();
    const seen = new Set<PolicyGenome3D>();
    const candidates: PolicyGenome3D[] = [];
    for (const h of history.slice(Math.floor(history.length / 3))) {
      if (!seen.has(h.champion)) {
        seen.add(h.champion);
        candidates.push(h.champion);
      }
    }
    let pick: PolicyGenome3D | null = null;
    let pickScore = -Infinity;
    const minSurv = Math.max(MIN_SURVIVED[robot], 8 - CONTROL_DT / 2);
    for (const c of candidates) {
      const s = robustScore(env, c, config, minSurv);
      if (s > pickScore) {
        pickScore = s;
        pick = c;
      }
    }
    if (!pick) {
      pick = trainer.getChampion();
      pickScore = robustScore(env, pick, config, MIN_SURVIVED[robot]);
    }
    const champion = finalizeGenome(env, pick, config);
    champion.id = `${robot}-${algorithm}-arena-it${champion.iteration}`;
    console.log(
      `[${robot}/${algorithm}/s${seed}] picked it${champion.iteration}: d=${champion.distance}m surv=${champion.survivedSeconds}s robust=${pickScore.toFixed(2)}m | ${trainSeconds.toFixed(0)}s`,
    );
    return {
      robot,
      algorithm,
      seed,
      sigma: config.sigma,
      learningRate: config.learningRate,
      iterations: iters,
      champion,
      robustDistance: pickScore,
      trainSeconds,
    };
  } finally {
    env.dispose();
  }
}

// ------------------------------------------------------------------ code generation

const num = (v: number): string => String(r4(v));
const arr = (vs: number[]): string => `[${vs.map(num).join(',')}]`;

function genomeLiteral(g: PolicyGenome3D): string {
  return `{
  id: ${JSON.stringify(g.id)},
  weights: ${arr(g.weights)},
  layerSizes: ${JSON.stringify(g.layerSizes)},
  obsMean: ${arr(g.obsMean ?? [])},
  obsStd: ${arr(g.obsStd ?? [])},
  iteration: ${g.iteration},
  returnScore: ${num(g.returnScore)},
  distance: ${num(g.distance)},
  meanSpeed: ${num(g.meanSpeed)},
  survivedSeconds: ${num(g.survivedSeconds)},
}`;
}

function writeAlgoPresets(results: Record<string, CachedAlgo>): void {
  const blocks: string[] = [];
  for (const robot of ROBOTS) {
    for (const algorithm of BAKED_ALGOS) {
      const c = results[`${robot}-${algorithm}`];
      const name = `${robot.toUpperCase()}_${algorithm.replace('-', '_').toUpperCase()}`;
      blocks.push(
        `// ${robot} / ${algorithm}: seed ${c.seed}, sigma ${c.sigma}, lr ${c.learningRate}, ${c.iterations} iterations.\nconst ${name}: PolicyGenome3D = ${genomeLiteral(c.champion)};`,
      );
    }
  }
  const src = `/* eslint-disable */
// AUTO-GENERATED by scripts/bake-algo-presets.ts - do not edit by hand.
// Real MuJoCo 4.1.0 champions for the 3-Algorithm Arena, trained headlessly on flat terrain
// (8 s episodes, g = 9.81). Sep-CMA-ES reuses TRAINED_PRESETS_3D[robot].champion; ARS V2-t and
// OpenAI ES were trained by RL3DTrainer and re-measured from these exact 4-decimal weights.
import type { Algorithm3DId, PolicyGenome3D, RobotId3D } from '../types/rl3d';
import { TRAINED_PRESETS_3D } from './presets';

${blocks.join('\n\n')}

export const ALGO_PRESETS_3D: Record<RobotId3D, Record<Algorithm3DId, PolicyGenome3D>> = {
${ROBOTS.map(
  (r) => `  ${r}: {
    ars: ${r.toUpperCase()}_ARS,
    'sep-cma-es': TRAINED_PRESETS_3D.${r}.champion,
    'openai-es': ${r.toUpperCase()}_OPENAI_ES,
  },`,
).join('\n')}
};
`;
  writeFileSync(OUT_PATH, src);
  console.log(`wrote ${OUT_PATH} (${(Buffer.byteLength(src) / 1024).toFixed(1)} KB)`);
}

// ------------------------------------------------------------------ main

mkdirSync(CACHE_DIR, { recursive: true });
if (!assembleOnly) {
  for (const robot of robots) {
    for (const algorithm of algos) {
      for (const seed of seeds) {
        const result = await trainOne(robot, algorithm, seed);
        // Re-read right before writing so parallel processes sweeping other seeds are respected.
        const prev = readCache(robot, algorithm);
        if (!prev || result.robustDistance > prev.robustDistance) {
          writeFileSync(cachePath(robot, algorithm), JSON.stringify(result));
          console.log(`[${robot}/${algorithm}] cached seed ${seed} (robust ${result.robustDistance.toFixed(2)} m)`);
        }
      }
    }
  }
}

const cached: Record<string, CachedAlgo> = {};
console.log('\n| robot | algorithm | seed | distance | survived | robust | target |');
console.log('|---|---|---|---|---|---|---|');
for (const robot of ROBOTS) {
  for (const algorithm of BAKED_ALGOS) {
    const c = readCache(robot, algorithm);
    if (!c) continue;
    cached[`${robot}-${algorithm}`] = c;
    console.log(
      `| ${robot} | ${algorithm} | ${c.seed} | ${c.champion.distance.toFixed(2)} m | ${c.champion.survivedSeconds.toFixed(2)} s | ${c.robustDistance.toFixed(2)} m | >= ${TARGETS[robot][algorithm] ?? 0} m |`,
    );
  }
}
if (write) {
  const missing = ROBOTS.flatMap((r) => BAKED_ALGOS.map((a) => `${r}-${a}`)).filter((k) => !cached[k]);
  if (missing.length > 0) throw new Error(`cannot write algo presets: no cache for ${missing.join(', ')}`);
  writeAlgoPresets(cached);
}
