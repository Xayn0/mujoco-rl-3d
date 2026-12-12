/**
 * Bakes REAL trained MuJoCo 4.1.0 locomotion champions into src/rl/presets.ts.
 *
 *   npx vite-node scripts/train-mujoco-presets.ts
 *   npx vite-node scripts/train-mujoco-presets.ts -- --robots=humanoid3d --algos=ars,sep-cma-es --iters=150
 *   npx vite-node scripts/train-mujoco-presets.ts -- --robots=ant3d --no-write   (cache only, for parallel runs)
 *   npx vite-node scripts/train-mujoco-presets.ts -- --assemble                  (write presets.ts from cache)
 *
 * Every robot is trained on flat terrain (8 s episodes, g = 9.81) with each requested algorithm.
 * Candidate champions are rounded to 4 decimals and re-evaluated in the real MujocoRobotEnv, plus
 * three tiny weight-jitter replays, so the baked policy is robust to rounding / libm differences.
 * Per-robot results are cached in node_modules/.cache/mujoco-rl3d-presets/<robot>.json.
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
  ROBOT_META_3D,
  type Algorithm3DId,
  type IterationStats3D,
  type PolicyGenome3D,
  type RL3DConfig,
  type RobotId3D,
} from '../src/types/rl3d';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const CACHE_DIR = join(ROOT, 'node_modules', '.cache', 'mujoco-rl3d-presets');
const PRESETS_PATH = join(ROOT, 'src', 'rl', 'presets.ts');
const ROBOTS: RobotId3D[] = ['ant3d', 'quadruped3d', 'humanoid3d'];

/** Benchmarks the baked (rounded) champion must clear; mirrored in convergence3d.test.ts. */
const TARGETS: Record<RobotId3D, { distance: number; survived: number; margin: number }> = {
  ant3d: { distance: 6.0, survived: 7.9, margin: 3.0 },
  quadruped3d: { distance: 6.0, survived: 7.9, margin: 3.0 },
  humanoid3d: { distance: 3.5, survived: 7.5, margin: 2.0 },
};
const SNAPSHOT_ITERATIONS = [1, 10, 25, 50];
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
const algos = (flag('algos')?.split(',') ?? ['ars', 'sep-cma-es']) as Algorithm3DId[];
const iters = Number(flag('iters') ?? 150);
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

interface Diagnostics {
  meanUp: number;
  minUp: number;
  meanZ: number;
  finalY: number;
  yawDeg: number;
}

function evalWithDiagnostics(env: MujocoRobotEnv, genome: PolicyGenome3D, config: RL3DConfig) {
  const nominal = ROBOT_META_3D[config.robot].nominalTorsoZ;
  let n = 0;
  let upSum = 0;
  let minUp = 1;
  let zSum = 0;
  let lastObs: number[] = [];
  const res = evaluateGenomeHeadless(env, genome, config, (obs) => {
    const up = 1 - 2 * (obs[2] * obs[2] + obs[3] * obs[3]);
    upSum += up;
    minUp = Math.min(minUp, up);
    zSum += obs[0] + nominal;
    lastObs = obs;
    n++;
  });
  const frame = env.getCurrentFrame();
  const [w, x, y, z] = lastObs.slice(1, 5);
  const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  const diag: Diagnostics = {
    meanUp: upSum / Math.max(1, n),
    minUp,
    meanZ: zSum / Math.max(1, n),
    finalY: frame.torsoPos[1],
    yawDeg: (yaw * 180) / Math.PI,
  };
  return { res, diag };
}

/** Re-evaluates rounded weights; stats on the returned genome are exactly what tests will measure. */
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

/** Worst-case (rounded + jittered replays) distance, or -Infinity if any replay falls early. */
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

interface CachedRobot {
  robot: RobotId3D;
  algorithm: Algorithm3DId;
  config: Partial<RL3DConfig>;
  iterations: number;
  baseline: PolicyGenome3D;
  champion: PolicyGenome3D;
  snapshots: Array<{ iteration: number; genome: PolicyGenome3D }>;
  history: Array<Omit<IterationStats3D, 'champion'>>;
  diagnostics: { baseline: Diagnostics; champion: Diagnostics };
  robustDistance: number;
  trainSeconds: number;
}

async function trainRobot(robot: RobotId3D): Promise<CachedRobot> {
  const target = TARGETS[robot];
  let best: CachedRobot | null = null;
  for (const algorithm of algos) {
    const config: RL3DConfig = {
      ...DEFAULT_RL3D_CONFIG,
      robot,
      algorithm,
      terrain: 'flat',
      gravity: 9.81,
      episodeSeconds: 8,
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
            `[${robot}/${algorithm}] it${i} best=${st.bestReturn.toFixed(1)} champ d=${st.champion.distance.toFixed(2)}m surv=${st.champion.survivedSeconds.toFixed(2)}s`,
          );
        }
      }
      const trainSeconds = (performance.now() - t0) / 1000;
      const history = trainer.getHistory();

      // Distinct champions over the second half of training are the candidate pool.
      const seen = new Set<PolicyGenome3D>();
      const candidates: PolicyGenome3D[] = [];
      for (const h of history.slice(Math.floor(history.length / 2))) {
        if (!seen.has(h.champion)) {
          seen.add(h.champion);
          candidates.push(h.champion);
        }
      }
      let pick: PolicyGenome3D | null = null;
      let pickScore = -Infinity;
      for (const c of candidates) {
        const s = robustScore(env, c, config, Math.max(target.survived, 8 - CONTROL_DT / 2));
        if (s > pickScore) {
          pickScore = s;
          pick = c;
        }
      }
      if (!pick) {
        console.warn(`[${robot}/${algorithm}] no robust full-survival candidate; falling back to final champion`);
        pick = trainer.getChampion();
        pickScore = robustScore(env, pick, config, target.survived);
      }

      const baseline = finalizeGenome(env, history[0].champion, config);
      const champion = finalizeGenome(env, pick, config);
      const snapshots = SNAPSHOT_ITERATIONS.filter((it) => it < champion.iteration && it <= history.length).map((it) => ({
        iteration: it,
        genome: it === 1 ? baseline : finalizeGenome(env, history[it - 1].champion, config),
      }));
      const diagnostics = {
        baseline: evalWithDiagnostics(env, roundGenome(history[0].champion), config).diag,
        champion: evalWithDiagnostics(env, champion, config).diag,
      };
      console.log(
        `[${robot}/${algorithm}] picked it${champion.iteration}: d=${champion.distance}m surv=${champion.survivedSeconds}s R=${champion.returnScore} robust=${pickScore.toFixed(2)}m | baseline d=${baseline.distance}m | ${trainSeconds.toFixed(0)}s`,
        diagnostics.champion,
      );
      const result: CachedRobot = {
        robot,
        algorithm,
        config: {
          robot,
          algorithm,
          terrain: 'flat',
          gravity: 9.81,
          episodeSeconds: 8,
          populationSize: config.populationSize,
          eliteFraction: config.eliteFraction,
          sigma: config.sigma,
          learningRate: config.learningRate,
          hiddenLayers: [config.hiddenLayers[0], config.hiddenLayers[1]],
          seed: config.seed,
        },
        iterations: iters,
        baseline,
        champion,
        snapshots,
        history: history.map((h) => ({
          iteration: h.iteration,
          bestReturn: r4(h.bestReturn),
          meanReturn: r4(h.meanReturn),
          bestDistance: r4(h.bestDistance),
          meanSpeed: r4(h.meanSpeed),
          sigma: r4(h.sigma),
          elapsedPhysicsSteps: h.elapsedPhysicsSteps,
        })),
        diagnostics,
        robustDistance: pickScore,
        trainSeconds,
      };
      const passes =
        champion.distance >= target.distance &&
        champion.survivedSeconds >= target.survived &&
        champion.distance - baseline.distance >= target.margin;
      const bestPasses =
        best !== null &&
        best.champion.distance >= target.distance &&
        best.champion.survivedSeconds >= target.survived &&
        best.champion.distance - best.baseline.distance >= target.margin;
      if (!best || (passes && !bestPasses) || (passes === bestPasses && result.robustDistance > best.robustDistance)) {
        best = result;
      }
    } finally {
      env.dispose();
    }
  }
  return best!;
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

function robotBlock(c: CachedRobot): string {
  const P = c.robot.toUpperCase();
  const lines: string[] = [];
  lines.push(`// ${c.robot}: ${c.algorithm}, ${c.iterations} iterations, picked champion from iteration ${c.champion.iteration}.`);
  lines.push(`const ${P}_BASELINE: PolicyGenome3D = ${genomeLiteral(c.baseline)};`);
  const snapRefs = new Map<number, string>([[1, `${P}_BASELINE`]]);
  for (const s of c.snapshots) {
    if (s.iteration === 1) continue;
    const name = `${P}_IT${s.iteration}`;
    snapRefs.set(s.iteration, name);
    lines.push(`const ${name}: PolicyGenome3D = ${genomeLiteral(s.genome)};`);
  }
  lines.push(`const ${P}_CHAMPION: PolicyGenome3D = ${genomeLiteral(c.champion)};`);
  snapRefs.set(c.champion.iteration, `${P}_CHAMPION`);
  const snapIters = [...snapRefs.keys()].sort((a, b) => a - b);
  // History rows reference the latest baked genome at or before their iteration (shared, never duplicated);
  // the row's own metrics are the real per-iteration training statistics.
  const refFor = (it: number): string => {
    let ref = `${P}_BASELINE`;
    for (const s of snapIters) if (s <= it) ref = snapRefs.get(s)!;
    return ref;
  };
  const historyRows = c.history
    .map((h) => `h(${h.iteration},${num(h.bestReturn)},${num(h.meanReturn)},${num(h.bestDistance)},${num(h.meanSpeed)},${num(h.sigma)},${h.elapsedPhysicsSteps},${refFor(h.iteration)})`)
    .join(',\n    ');
  const label = `${ROBOT_META_3D[c.robot].name} - ${c.champion.distance.toFixed(2)} m in 8 s (${c.algorithm.toUpperCase()}, it ${c.champion.iteration})`;
  lines.push(`const ${P}_PRESET: TrainedPreset3D = {
  robot: '${c.robot}',
  label: ${JSON.stringify(label)},
  config: ${JSON.stringify(c.config)},
  baseline: ${P}_BASELINE,
  champion: ${P}_CHAMPION,
  history: [
    ${historyRows},
  ],
  milestones: [${snapIters.map((it) => `{ iteration: ${it}, genome: ${snapRefs.get(it)} }`).join(', ')}],
};`);
  return lines.join('\n\n');
}

function writePresets(results: Record<RobotId3D, CachedRobot>): void {
  const src = `/* eslint-disable */
// AUTO-GENERATED by scripts/train-mujoco-presets.ts - do not edit by hand.
// Real MuJoCo 4.1.0 RL champions trained headlessly on flat terrain (8 s episodes, g = 9.81).
// Weights / observation statistics are rounded to 4 decimals and every reported metric was
// re-measured from these exact rounded weights inside MujocoRobotEnv.
import type { IterationStats3D, PolicyGenome3D, RobotId3D, TrainedPreset3D } from '../types/rl3d';

const h = (
  iteration: number,
  bestReturn: number,
  meanReturn: number,
  bestDistance: number,
  meanSpeed: number,
  sigma: number,
  elapsedPhysicsSteps: number,
  champion: PolicyGenome3D,
): IterationStats3D => ({ iteration, bestReturn, meanReturn, bestDistance, meanSpeed, sigma, elapsedPhysicsSteps, champion });

${ROBOTS.map((r) => robotBlock(results[r])).join('\n\n')}

export const TRAINED_PRESETS_3D: Record<RobotId3D, TrainedPreset3D> = {
  ant3d: ANT3D_PRESET,
  quadruped3d: QUADRUPED3D_PRESET,
  humanoid3d: HUMANOID3D_PRESET,
};
`;
  writeFileSync(PRESETS_PATH, src);
  console.log(`wrote ${PRESETS_PATH} (${(Buffer.byteLength(src) / 1024).toFixed(1)} KB)`);
}

function report(results: Partial<Record<RobotId3D, CachedRobot>>): void {
  const rows = ROBOTS.filter((r) => results[r]).map((r) => {
    const c = results[r]!;
    const fmt = (g: PolicyGenome3D) =>
      `${g.distance.toFixed(2)} m, ${g.meanSpeed.toFixed(2)} m/s, ${g.survivedSeconds.toFixed(2)} s, R=${g.returnScore.toFixed(1)}`;
    return `| ${r} | ${c.algorithm} | ${c.iterations} (champ it ${c.champion.iteration}) | ${fmt(c.baseline)} | ${fmt(c.champion)} | +${(c.champion.distance - c.baseline.distance).toFixed(2)} m | up mean ${c.diagnostics.champion.meanUp.toFixed(3)} min ${c.diagnostics.champion.minUp.toFixed(3)}, y ${c.diagnostics.champion.finalY.toFixed(2)} m, yaw ${c.diagnostics.champion.yawDeg.toFixed(0)} deg |`;
  });
  console.log('\n| robot | algorithm | iterations | Gen-1 baseline | baked champion | gain | gait |');
  console.log('|---|---|---|---|---|---|---|');
  for (const row of rows) console.log(row);
}

// ------------------------------------------------------------------ main

mkdirSync(CACHE_DIR, { recursive: true });
if (!assembleOnly) {
  for (const robot of robots) {
    const result = await trainRobot(robot);
    writeFileSync(join(CACHE_DIR, `${robot}.json`), JSON.stringify(result));
  }
}
const cached: Partial<Record<RobotId3D, CachedRobot>> = {};
for (const r of ROBOTS) {
  const p = join(CACHE_DIR, `${r}.json`);
  if (existsSync(p)) cached[r] = JSON.parse(readFileSync(p, 'utf8')) as CachedRobot;
}
report(cached);
if (write) {
  const missing = ROBOTS.filter((r) => !cached[r]);
  if (missing.length > 0) throw new Error(`cannot write presets: no trained cache for ${missing.join(', ')}`);
  writePresets(cached as Record<RobotId3D, CachedRobot>);
}
