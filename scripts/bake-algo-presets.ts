/**
 * Bakes REAL MuJoCo 4.1.0 champions for the 3-Algorithm Arena into src/rl/data/arena-presets.json.
 *
 *   npx vite-node scripts/bake-algo-presets.ts -- --robots=quadruped3d --algos=ars --no-write
 *   npx vite-node scripts/bake-algo-presets.ts -- --robots=ant3d --algos=openai-es --seeds=7,11 --iters=200 --no-write
 *   npx vite-node scripts/bake-algo-presets.ts -- --assemble          (write the JSON from cache)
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
import {
  ARENA_PRESETS_FORMAT,
  BAKED_ARENA_ALGORITHMS,
  PRESET_ROBOTS,
  encodeGenome,
  formatPresetJson,
  type ArenaPresetRecord,
  type ArenaPresetsFile,
  type BakedArenaAlgorithm,
} from '../src/rl/presetFormat';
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
import { cliFlag as flag, distinctChampions, finalizeGenome, robustScore } from './lib/bakeUtils';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const CACHE_DIR = join(ROOT, 'node_modules', '.cache', 'mujoco-rl3d-algo-presets');
const OUT_PATH = join(ROOT, 'src', 'rl', 'data', 'arena-presets.json');
const ROBOTS = PRESET_ROBOTS;
const BAKED_ALGOS = BAKED_ARENA_ALGORITHMS;

/** Minimum baked distances; mirrored in src/sim/__tests__/algoArena.test.ts. */
const TARGETS: Record<RobotId3D, Partial<Record<Algorithm3DId, number>>> = {
  quadruped3d: { ars: 8, 'openai-es': 3 },
  ant3d: { ars: 8, 'openai-es': 3 },
  humanoid3d: { ars: 3, 'openai-es': 1.5 },
};
const MIN_SURVIVED: Record<RobotId3D, number> = { ant3d: 7.9, quadruped3d: 7.9, humanoid3d: 7.5 };

// ------------------------------------------------------------------ CLI

const robots = (flag('robots')?.split(',') ?? ROBOTS) as RobotId3D[];
const algos = (flag('algos')?.split(',') ?? BAKED_ALGOS) as BakedArenaAlgorithm[];
const iters = Number(flag('iters') ?? 150);
const seeds = (flag('seeds')?.split(',') ?? [String(DEFAULT_RL3D_CONFIG.seed)]).map(Number);
const sigmaOverride = flag('sigma') !== undefined ? Number(flag('sigma')) : undefined;
const lrOverride = flag('lr') !== undefined ? Number(flag('lr')) : undefined;
const assembleOnly = flag('assemble') === 'true';
const write = flag('no-write') !== 'true';

// ------------------------------------------------------------------ helpers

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
    const candidates = distinctChampions(history, Math.floor(history.length / 3));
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

// ------------------------------------------------------------------ JSON output

function writeAlgoPresets(results: Record<string, CachedAlgo>): void {
  const lanes = (robot: RobotId3D): Record<BakedArenaAlgorithm, ArenaPresetRecord> => {
    const rec = (algorithm: BakedArenaAlgorithm): ArenaPresetRecord => {
      const c = results[`${robot}-${algorithm}`];
      return { seed: c.seed, sigma: c.sigma, learningRate: c.learningRate, iterations: c.iterations, genome: encodeGenome(c.champion) };
    };
    return { ars: rec('ars'), 'openai-es': rec('openai-es') };
  };
  const file: ArenaPresetsFile = {
    format: ARENA_PRESETS_FORMAT,
    generator: 'scripts/bake-algo-presets.ts',
    description:
      'Real MuJoCo 4.1.0 champions for the 3-algorithm arena, trained headlessly on flat terrain (8 s episodes, g = 9.81) by RL3DTrainer and re-measured from these exact 4-decimal weights. The Sep-CMA-ES lane reuses the trained preset champion.',
    presets: { ant3d: lanes('ant3d'), quadruped3d: lanes('quadruped3d'), humanoid3d: lanes('humanoid3d') },
  };
  const src = formatPresetJson(file);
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
