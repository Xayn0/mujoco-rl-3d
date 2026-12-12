import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RL3D_CONFIG,
  ROBOT_META_3D,
  type PolicyGenome3D,
  type RL3DConfig,
  type TrainedPreset3D,
} from '../../types/rl3d';
import {
  RunningObsStats,
  computeParamCount,
  createInitialWeights,
  forwardPolicy,
  getPolicyLayerSizes,
} from '../policy';
import { createRng } from '../prng';
import { POLICY_FORMAT_3D, exportPolicyJson, importPolicyJson } from '../serialization';
import { RL3DTrainer, type RL3DEvalResult, type RL3DEvaluator } from '../trainers';

/**
 * Smooth non-linear coupled control benchmark (stand-in for MuJoCo): 8 coupled joints must be driven to
 * non-trivial target angles by a tanh policy that sees the usual 27-dim quadruped observation layout.
 * Gravity/terrain shift the target pose so environment changes genuinely change returns.
 */
const BENCH_STEPS = 40;
function benchmarkEvaluator(genome: PolicyGenome3D, config: RL3DConfig, onObs?: (obs: number[]) => void): RL3DEvalResult {
  const act = ROBOT_META_3D[config.robot].actDim;
  const obsDim = ROBOT_META_3D[config.robot].obsDim;
  const q = new Array<number>(act).fill(0);
  const qd = new Array<number>(act).fill(0);
  const terrainShift = config.terrain === 'flat' ? 0 : config.terrain === 'bumps' ? 0.25 : 0.5;
  const gShift = 0.05 * (config.gravity - 9.81);
  let ret = 0;
  for (let t = 0; t < BENCH_STEPS; t++) {
    const obs = new Array<number>(obsDim).fill(0);
    let qm = 0;
    for (let j = 0; j < act; j++) qm += q[j] / act;
    obs[0] = 0.3 * Math.tanh(qm * 3);
    obs[1] = 1;
    obs[5] = 1.5 + 0.4 * Math.sin(0.2 * t);
    for (let j = 0; j < act; j++) {
      obs[11 + j] = q[j];
      obs[11 + act + j] = qd[j];
    }
    if (onObs) onObs(obs);
    const { actions } = forwardPolicy(genome.weights, genome.layerSizes, obs, genome.obsMean, genome.obsStd);
    let cost = 0;
    for (let j = 0; j < act; j++) {
      const target = 0.6 * Math.sin(1.3 * j + 0.5) + terrainShift * (j % 2 === 0 ? 1 : -1) + gShift;
      const coupling = 0.15 * Math.tanh(q[(j + 1) % act] - q[(j + act - 1) % act]);
      qd[j] = 0.8 * qd[j] + 0.5 * actions[j] + coupling - 0.2 * q[j];
      q[j] += 0.3 * qd[j];
      const err = q[j] - target;
      cost += err * err + 0.01 * actions[j] * actions[j];
    }
    ret -= cost;
  }
  return { returnScore: ret, distance: 3 + ret * 0.01, meanSpeed: 1, survivedSeconds: config.episodeSeconds, steps: BENCH_STEPS };
}

const SMALL_CONFIG: RL3DConfig = {
  ...DEFAULT_RL3D_CONFIG,
  hiddenLayers: [8, 8],
  populationSize: 24,
  episodeSeconds: 4,
};

function trainFor(algorithm: RL3DConfig['algorithm'], iterations: number, overrides: Partial<RL3DConfig> = {}) {
  const trainer = new RL3DTrainer({ ...SMALL_CONFIG, algorithm, ...overrides });
  const first = trainer.stepIteration(benchmarkEvaluator);
  let last = first;
  for (let i = 1; i < iterations; i++) last = trainer.stepIteration(benchmarkEvaluator);
  return { trainer, first, last };
}

describe('prng', () => {
  it('is deterministic and never relies on Math.random', () => {
    const a = createRng(42);
    const b = createRng(42);
    for (let i = 0; i < 50; i++) expect(a.next()).toBe(b.next());
    expect(createRng(1).next()).not.toBe(createRng(2).next());
  });

  it('gaussian has mean ~0, std ~1; range stays in bounds; fork is stable and independent', () => {
    const rng = createRng(7);
    const xs = Array.from({ length: 20000 }, () => rng.gaussian());
    const m = xs.reduce((s, v) => s + v, 0) / xs.length;
    const v = xs.reduce((s, x) => s + (x - m) ** 2, 0) / xs.length;
    expect(Math.abs(m)).toBeLessThan(0.03);
    expect(Math.abs(Math.sqrt(v) - 1)).toBeLessThan(0.03);
    for (let i = 0; i < 1000; i++) {
      const r = rng.range(-2, 3);
      expect(r).toBeGreaterThanOrEqual(-2);
      expect(r).toBeLessThan(3);
    }
    expect(createRng(9).fork(3).next()).toBe(createRng(9).fork(3).next());
    expect(createRng(9).fork(3).next()).not.toBe(createRng(9).fork(4).next());
  });
});

describe('policy', () => {
  it('computes layer sizes with clamped hidden widths and matching parameter counts', () => {
    expect(getPolicyLayerSizes('humanoid3d', [16, 12])).toEqual([31, 16, 12, 10]);
    expect(getPolicyLayerSizes('ant3d', [1, 500])).toEqual([27, 4, 64, 8]);
    expect(computeParamCount([27, 16, 12, 8])).toBe(27 * 16 + 16 + 16 * 12 + 12 + 12 * 8 + 8);
    const sizes = getPolicyLayerSizes('quadruped3d', [16, 12]);
    expect(createInitialWeights(sizes, createRng(1))).toHaveLength(computeParamCount(sizes));
  });

  it('initialises the action layer much smaller than hidden layers and forward output is bounded', () => {
    const sizes = [27, 32, 32, 8];
    const w = createInitialWeights(sizes, createRng(5));
    const hiddenEnd = 27 * 32 + 32 + 32 * 32 + 32;
    const rms = (xs: number[]) => Math.sqrt(xs.reduce((s, v) => s + v * v, 0) / xs.length);
    const hiddenRms = rms(w.slice(0, 27 * 32));
    const outRms = rms(w.slice(hiddenEnd, hiddenEnd + 32 * 8));
    expect(outRms).toBeLessThan(hiddenRms * 0.3);
    const res = forwardPolicy(w, sizes, Array(27).fill(50));
    expect(res.actions).toHaveLength(8);
    expect(res.hidden1).toHaveLength(32);
    expect(res.hidden2).toHaveLength(32);
    for (const a of res.actions) expect(Math.abs(a)).toBeLessThanOrEqual(1);
  });

  it('forwardPolicy survives non-finite inputs and weights and applies normalization', () => {
    const sizes = [27, 8, 8, 8];
    const w = createInitialWeights(sizes, createRng(3));
    w[0] = NaN;
    w[5] = Infinity;
    const obs = Array(27).fill(0.2);
    obs[3] = NaN;
    obs[4] = -Infinity;
    const res = forwardPolicy(w, sizes, obs);
    for (const a of [...res.actions, ...res.hidden1, ...res.hidden2, ...res.normalizedObs]) {
      expect(Number.isFinite(a)).toBe(true);
    }
    const mean = Array(27).fill(0.2);
    const std = Array(27).fill(0.5);
    const n = forwardPolicy(w, sizes, Array(27).fill(0.7), mean, std).normalizedObs;
    expect(n[0]).toBeCloseTo(1, 10);
    const clipped = forwardPolicy(w, sizes, Array(27).fill(1000), mean, std).normalizedObs;
    expect(clipped[0]).toBe(8);
  });
});

describe('RunningObsStats (Welford)', () => {
  it('matches batch mean and sample std', () => {
    const rng = createRng(11);
    const data: number[][] = [];
    for (let i = 0; i < 4000; i++) data.push([3 + 2 * rng.gaussian(), -1 + 0.5 * rng.gaussian(), 10 * rng.gaussian()]);
    const stats = new RunningObsStats(3);
    stats.updateBatch(data);
    const mean = stats.getMean();
    const std = stats.getStd();
    for (let d = 0; d < 3; d++) {
      const col = data.map((r) => r[d]);
      const m = col.reduce((s, v) => s + v, 0) / col.length;
      const sd = Math.sqrt(col.reduce((s, v) => s + (v - m) ** 2, 0) / (col.length - 1));
      expect(mean[d]).toBeCloseTo(m, 9);
      expect(std[d]).toBeCloseTo(sd, 9);
    }
    const z = stats.normalize([3, -1, 0]);
    expect(Math.abs(z[0])).toBeLessThan(0.1);
  });

  it('clamps tiny std, clips outliers, and ignores / neutralises NaN', () => {
    const stats = new RunningObsStats(2);
    for (let i = 0; i < 50; i++) stats.update([1, i % 2]);
    expect(stats.getStd()[0]).toBe(0.05);
    expect(stats.normalize([1000, 0.5])[0]).toBe(8);
    expect(stats.normalize([-1000, 0.5])[0]).toBe(-8);
    const before = stats.getMean();
    stats.update([NaN, 1]);
    stats.update([Infinity, 1]);
    expect(stats.getCount()).toBe(50);
    expect(stats.getMean()).toEqual(before);
    expect(stats.normalize([NaN, Infinity])).toEqual([0, 0]);
  });

  it('load / reset round-trip', () => {
    const stats = new RunningObsStats();
    stats.load([1, 2], [0.5, 4]);
    expect(stats.getMean()).toEqual([1, 2]);
    expect(stats.getStd()[0]).toBeCloseTo(0.5, 9);
    expect(stats.getStd()[1]).toBeCloseTo(4, 9);
    stats.load([1], [NaN]);
    expect(stats.getCount()).toBe(0);
    stats.load([1, 2], [0.5, 4]);
    stats.reset();
    expect(stats.getCount()).toBe(0);
    expect(stats.getStd()).toEqual([1, 1]);
  });
});

describe('trainers improve a coupled non-linear control benchmark', () => {
  const cases: Array<{ algorithm: RL3DConfig['algorithm']; iters: number }> = [
    { algorithm: 'ars', iters: 60 },
    { algorithm: 'sep-cma-es', iters: 60 },
    { algorithm: 'openai-es', iters: 60 },
  ];
  for (const { algorithm, iters } of cases) {
    it(`${algorithm} substantially improves return`, () => {
      const { trainer, first, last } = trainFor(algorithm, iters);
      const initial = first.meanReturn;
      const finalBest = trainer.getChampion().returnScore;
      // eslint-disable-next-line no-console
      console.log(`[bench] ${algorithm}: iter1 mean=${first.meanReturn.toFixed(3)} best=${first.bestReturn.toFixed(3)} | iter${iters} mean=${last.meanReturn.toFixed(3)} champion=${finalBest.toFixed(3)}`);
      expect(trainer.getIteration()).toBe(iters);
      expect(trainer.getHistory()).toHaveLength(iters);
      expect(finalBest).toBeGreaterThan(first.bestReturn);
      // Cut the cost (distance below the zero-cost optimum) of the iteration-1 population mean by >= 80%.
      expect(finalBest).toBeGreaterThan(initial * 0.2);
      expect(last.meanReturn).toBeGreaterThan(initial * 0.7);
      expect(last.champion.weights.every(Number.isFinite)).toBe(true);
    });
  }

  it('is deterministic for a fixed seed', () => {
    const a = trainFor('ars', 5).trainer.getChampion();
    const b = trainFor('ars', 5).trainer.getChampion();
    expect(a.weights).toEqual(b.weights);
    expect(a.returnScore).toBe(b.returnScore);
  });

  it('records milestones, cumulative physics steps and feeds the Welford stats', () => {
    const { trainer } = trainFor('ars', 12);
    expect(trainer.getMilestones().map((m) => m.iteration)).toEqual([1, 2, 5, 10]);
    const hist = trainer.getHistory();
    expect(hist[hist.length - 1].elapsedPhysicsSteps).toBeGreaterThan(hist[0].elapsedPhysicsSteps);
    const obs = trainer.getObsStats();
    expect(obs.count).toBeGreaterThan(1000);
    expect(obs.mean).toHaveLength(27);
    const snap = trainer.getSnapshot();
    expect(snap.paramCount).toBe(computeParamCount(snap.layerSizes));
    expect(trainer.getPopulation().length).toBeGreaterThan(SMALL_CONFIG.populationSize);
    expect(trainer.getChampion().obsMean).toBeDefined();
  });

  it('sep-cma-es keeps its per-coordinate step sizes inside [0.01, 0.8]', () => {
    const { trainer } = trainFor('sep-cma-es', 25, { sigma: 0.9 });
    const sigma = trainer.getHistory().map((h) => h.sigma);
    for (const s of sigma) {
      expect(s).toBeGreaterThanOrEqual(0.01 - 1e-9);
      expect(s).toBeLessThanOrEqual(0.8 + 1e-9);
    }
  });

  it('survives an evaluator that returns NaN', () => {
    const trainer = new RL3DTrainer(SMALL_CONFIG);
    const bad: RL3DEvaluator = () => ({ returnScore: NaN, distance: NaN, meanSpeed: NaN, survivedSeconds: NaN, steps: NaN });
    const stats = trainer.stepIteration(bad);
    expect(Number.isFinite(stats.bestReturn)).toBe(true);
    expect(trainer.getChampion().weights.every(Number.isFinite)).toBe(true);
  });
});

describe('config changes, presets and injection', () => {
  it('resets fully on robot / hidden layer change but only marks the champion stale for environment changes', () => {
    const { trainer } = trainFor('ars', 6);
    const champBefore = trainer.getChampion();
    expect(trainer.getSnapshot().championStale).toBe(false);

    trainer.updateConfig({ gravity: 3.7 });
    expect(trainer.getIteration()).toBe(6);
    expect(trainer.getSnapshot().championStale).toBe(true);
    expect(trainer.getHistory()).toHaveLength(6);

    // Next iteration must promote the best genome under the NEW environment even if its return is lower.
    const stats = trainer.stepIteration(benchmarkEvaluator);
    const snap = trainer.getSnapshot();
    expect(snap.championStale).toBe(false);
    expect(trainer.getChampion()).not.toBe(champBefore);
    expect(trainer.getChampion().returnScore).toBe(stats.bestReturn);
    expect(trainer.getChampion().iteration).toBe(7);

    trainer.updateConfig({ terrain: 'blocks' });
    expect(trainer.getSnapshot().championStale).toBe(true);
    trainer.updateConfig({ episodeSeconds: 6 });
    expect(trainer.getSnapshot().championStale).toBe(true);

    trainer.updateConfig({ hiddenLayers: [10, 6] });
    expect(trainer.getIteration()).toBe(0);
    expect(trainer.getHistory()).toHaveLength(0);
    expect(trainer.getMilestones()).toHaveLength(0);
    expect(trainer.getChampion().layerSizes).toEqual([27, 10, 6, 8]);

    trainer.updateConfig({ robot: 'humanoid3d' });
    expect(trainer.getChampion().layerSizes).toEqual([31, 10, 6, 10]);
    expect(trainer.getObsStats().mean).toHaveLength(31);
  });

  it('clamps out-of-range config patches', () => {
    const trainer = new RL3DTrainer(SMALL_CONFIG);
    trainer.updateConfig({ populationSize: 9999, sigma: -3, gravity: 1e9, learningRate: NaN });
    const cfg = trainer.getConfig();
    expect(cfg.populationSize).toBe(64);
    expect(cfg.sigma).toBe(0.005);
    expect(cfg.gravity).toBe(25);
    expect(cfg.learningRate).toBe(SMALL_CONFIG.learningRate);
  });

  it('injectPolicy validates weight count and installs a stale champion', () => {
    const trainer = new RL3DTrainer(SMALL_CONFIG);
    const n = computeParamCount(trainer.getChampion().layerSizes);
    expect(() => trainer.injectPolicy([1, 2, 3])).toThrow(RangeError);
    const w = Array.from({ length: n }, (_, i) => Math.sin(i) * 0.1);
    trainer.injectPolicy(w, Array(27).fill(0), Array(27).fill(1));
    expect(trainer.getChampion().weights).toEqual(w);
    expect(trainer.getSnapshot().championStale).toBe(true);
    expect(trainer.getObsStats().count).toBeGreaterThan(0);
  });

  it('loadPreset restores champion, history, milestones, obs stats and spawns a ghost swarm', () => {
    const { trainer: src } = trainFor('ars', 12);
    const champion = src.getChampion();
    const preset: TrainedPreset3D = {
      robot: 'quadruped3d',
      label: 'test preset',
      config: { hiddenLayers: [8, 8], algorithm: 'openai-es', terrain: 'bumps' },
      baseline: src.getMilestones()[0].genome,
      champion,
      history: src.getHistory(),
      milestones: src.getMilestones(),
    };
    const dst = new RL3DTrainer(DEFAULT_RL3D_CONFIG);
    dst.loadPreset(preset);
    expect(dst.getConfig().algorithm).toBe('openai-es');
    expect(dst.getConfig().terrain).toBe('bumps');
    expect(dst.getChampion().weights).toEqual(champion.weights);
    expect(dst.getIteration()).toBe(12);
    expect(dst.getHistory()).toHaveLength(12);
    expect(dst.getMilestones()).toHaveLength(src.getMilestones().length);
    expect(dst.getObsStats().count).toBeGreaterThan(0);
    expect(dst.getSnapshot().championStale).toBe(false);
    const ghosts = dst.getPopulation();
    expect(ghosts.length).toBeGreaterThanOrEqual(4);
    let maxDiff = 0;
    ghosts[0].weights.forEach((w, i) => {
      maxDiff = Math.max(maxDiff, Math.abs(w - champion.weights[i]));
    });
    expect(maxDiff).toBeGreaterThan(0);
    expect(maxDiff).toBeLessThan(0.2);

    // Training continues from the preset.
    const next = dst.stepIteration(benchmarkEvaluator);
    expect(next.iteration).toBe(13);

    const broken: TrainedPreset3D = { ...preset, champion: { ...champion, weights: champion.weights.slice(0, 10) } };
    expect(() => new RL3DTrainer(DEFAULT_RL3D_CONFIG).loadPreset(broken)).toThrow(RangeError);
  });
});

describe('serialization', () => {
  it('exports genome metadata faithfully (genome is authoritative) and round-trips', () => {
    const { trainer } = trainFor('sep-cma-es', 8);
    const genome = trainer.getChampion();
    // Config deliberately disagrees with the genome's hidden layers.
    const config: RL3DConfig = { ...trainer.getConfig(), hiddenLayers: [32, 32], seed: 123456 };
    const json = exportPolicyJson(genome, config);
    const raw = JSON.parse(json);
    expect(raw.format).toBe(POLICY_FORMAT_3D);
    expect(raw.config.hiddenLayers).toEqual([genome.layerSizes[1], genome.layerSizes[2]]);
    const back = importPolicyJson(json);
    expect(back).not.toBeNull();
    expect(back!.genome.weights).toEqual(genome.weights);
    expect(back!.genome.layerSizes).toEqual(genome.layerSizes);
    expect(back!.genome.obsMean).toEqual(genome.obsMean);
    expect(back!.genome.obsStd).toEqual(genome.obsStd);
    expect(back!.genome.returnScore).toBe(genome.returnScore);
    expect(back!.genome.iteration).toBe(genome.iteration);
    expect(back!.genome.id).toBe(genome.id);
    expect(back!.configPatch.seed).toBe(123456);
    expect(back!.configPatch.algorithm).toBe('sep-cma-es');
    expect(back!.configPatch.hiddenLayers).toEqual([8, 8]);
  });

  function validPayload(): { format: string; genome: Record<string, unknown>; config: Record<string, unknown> } {
    const sizes = getPolicyLayerSizes('quadruped3d', [8, 8]);
    const weights = createInitialWeights(sizes, createRng(1));
    return {
      format: POLICY_FORMAT_3D,
      genome: { id: 'x', weights, layerSizes: sizes, iteration: 3, returnScore: 1, distance: 2, meanSpeed: 3, survivedSeconds: 4 },
      config: { robot: 'quadruped3d', algorithm: 'ars', terrain: 'flat' },
    };
  }

  it('clamps crafted out-of-range numeric config fields', () => {
    const p = validPayload();
    p.config = {
      robot: 'quadruped3d',
      algorithm: 'openai-es',
      terrain: 'blocks',
      populationSize: 100000,
      episodeSeconds: -5,
      gravity: 1e12,
      sigma: 50,
      learningRate: 0,
      eliteFraction: 5,
      seed: -1,
    };
    const res = importPolicyJson(JSON.stringify(p))!;
    expect(res).not.toBeNull();
    expect(res.configPatch).toMatchObject({
      populationSize: 64,
      episodeSeconds: 2,
      gravity: 25,
      sigma: 1,
      learningRate: 0.0005,
      eliteFraction: 0.9,
      seed: 4294967295,
    });
    p.config = { populationSize: 0, gravity: -9, sigma: 0, eliteFraction: -1, episodeSeconds: 999, learningRate: 99, seed: 2 ** 40 + 5 };
    const lo = importPolicyJson(JSON.stringify(p))!;
    expect(lo.configPatch).toMatchObject({
      populationSize: 4,
      gravity: 0.5,
      sigma: 0.005,
      eliteFraction: 0.1,
      episodeSeconds: 20,
      learningRate: 1,
      seed: 5,
    });
  });

  it('rejects malformed, inconsistent and hostile payloads', () => {
    const good = validPayload();
    expect(importPolicyJson(JSON.stringify(good))).not.toBeNull();
    const bad = (mutate: (p: ReturnType<typeof validPayload>) => void): string | null => {
      const p = validPayload();
      mutate(p);
      return JSON.stringify(p);
    };
    const cases: Array<string | null> = [
      '',
      'not json',
      'null',
      '[]',
      JSON.stringify({ ...good, format: 'other' }),
      bad((p) => { (p.genome.weights as number[]).pop(); }),
      bad((p) => { (p.genome.weights as number[])[2] = null as unknown as number; }),
      bad((p) => { p.genome.weights = (p.genome.weights as number[]).map(String); }),
      bad((p) => { p.genome.layerSizes = [27, 8, 8]; }),
      bad((p) => { p.genome.layerSizes = [27, 999, 8, 8]; }),
      bad((p) => { p.genome.layerSizes = [27, 8.5, 8, 8]; }),
      bad((p) => { p.genome.layerSizes = [5, 8, 8, 2]; }),
      bad((p) => { p.config.robot = 'humanoid3d'; }),
      bad((p) => { p.genome.obsMean = [1, 2, 3]; p.genome.obsStd = [1, 2, 3]; }),
      bad((p) => { p.genome.obsMean = Array(27).fill(0); }),
      bad((p) => { p.genome.obsMean = Array(27).fill(0); p.genome.obsStd = Array(27).fill('1'); }),
    ];
    for (const c of cases) expect(importPolicyJson(c as string)).toBeNull();
    // Prototype-pollution style keys are inert and unknown config fields are dropped.
    const polluted = `{"__proto__":{"polluted":1},"format":"${POLICY_FORMAT_3D}","genome":${JSON.stringify(good.genome)},"config":{"robot":"bogus","terrain":7,"__proto__":{"x":1},"evil":true}}`;
    const res = importPolicyJson(polluted)!;
    expect(res).not.toBeNull();
    expect(Object.keys(res.configPatch)).toEqual(['hiddenLayers']);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
  });

  it('sanitizes non-finite score fields on export and import', () => {
    const { trainer } = trainFor('ars', 2);
    const genome = { ...trainer.getChampion(), returnScore: NaN, distance: Infinity };
    const back = importPolicyJson(exportPolicyJson(genome, trainer.getConfig()))!;
    expect(back.genome.returnScore).toBe(0);
    expect(back.genome.distance).toBe(0);
  });

  it('infers humanoid3d when config.robot is omitted for a 31/10 policy', () => {
    const sizes = getPolicyLayerSizes('humanoid3d', [8, 8]);
    const weights = createInitialWeights(sizes, createRng(7));
    const payload = {
      format: POLICY_FORMAT_3D,
      genome: { id: 'h-no-robot', weights, layerSizes: sizes, iteration: 4, returnScore: 10, distance: 1, meanSpeed: 0.2, survivedSeconds: 5 },
      config: { algorithm: 'ars', terrain: 'flat' },
    };
    const res = importPolicyJson(JSON.stringify(payload));
    expect(res).not.toBeNull();
    expect(res!.configPatch.robot).toBe('humanoid3d');
  });
});
