import {
  DEFAULT_RL3D_CONFIG,
  ROBOT_META_3D,
  type IterationStats3D,
  type PolicyGenome3D,
  type RL3DConfig,
  type TrainedPreset3D,
} from '../types/rl3d';
import { computeParamCount, createInitialWeights, getPolicyLayerSizes, RunningObsStats } from './policy';
import { createRng, type Rng } from './prng';
import { sanitizeRL3DConfigPatch } from './serialization';

export interface RL3DEvalResult {
  returnScore: number;
  distance: number;
  meanSpeed: number;
  survivedSeconds: number;
  steps: number;
}

/** Roll out one episode. `onObs` receives every RAW (un-normalized) observation seen during the rollout. */
export type RL3DEvaluator = (
  genome: PolicyGenome3D,
  config: RL3DConfig,
  onObs?: (obs: number[]) => void,
) => RL3DEvalResult;

export interface ObsStatsSnapshot {
  count: number;
  mean: number[];
  std: number[];
}

export interface RL3DTrainerSnapshot {
  config: RL3DConfig;
  iteration: number;
  layerSizes: number[];
  paramCount: number;
  championStale: boolean;
  sigma: number;
  totalPhysicsSteps: number;
  champion: PolicyGenome3D;
  population: PolicyGenome3D[];
  history: IterationStats3D[];
  milestones: Array<{ iteration: number; genome: PolicyGenome3D }>;
  obsStats: ObsStatsSnapshot;
}

const MILESTONE_ITERATIONS = new Set([1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100]);
const MILESTONE_LATE_STRIDE = 50;
const MAX_HISTORY = 5000;
const MAX_MILESTONES = 48;
/** Observation statistics are only handed to genomes once this many samples exist. */
const MIN_STATS_SAMPLES = 8;
const FAILED_ROLLOUT_RETURN = -1e6;
const GHOST_NOISE = 0.02;

const SIGMA_MIN = 0.01;
const SIGMA_MAX = 0.8;

/** Adam step size is learningRate * this factor (rank-normalized gradients give ~unit-scale Adam steps). */
const ADAM_LR_SCALE = 0.1;
const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPS = 1e-8;
const ES_L2 = 0.005;

const ALGO_SALT: Record<RL3DConfig['algorithm'], number> = { ars: 101, 'sep-cma-es': 202, 'openai-es': 303 };

interface CmaState {
  sigmaG: number;
  c: Float64Array;
  ps: Float64Array;
  pc: Float64Array;
  t: number;
}

interface AdamState {
  m: Float64Array;
  v: Float64Array;
  t: number;
}

function cloneGenome(g: PolicyGenome3D): PolicyGenome3D {
  return {
    ...g,
    weights: g.weights.slice(),
    layerSizes: g.layerSizes.slice(),
    obsMean: g.obsMean ? g.obsMean.slice() : undefined,
    obsStd: g.obsStd ? g.obsStd.slice() : undefined,
  };
}

function safeReturn(v: number): number {
  return Number.isFinite(v) ? v : FAILED_ROLLOUT_RETURN;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let s = 0;
  for (const v of values) s += v;
  return s / values.length;
}

function stdDev(values: number[]): number {
  if (values.length === 0) return 0;
  const m = mean(values);
  let s = 0;
  for (const v of values) s += (v - m) * (v - m);
  return Math.sqrt(s / values.length);
}

/** Centered ranks in [-0.5, 0.5] with averaged ranks for ties. */
function centeredRanks(values: number[]): number[] {
  const n = values.length;
  if (n <= 1) return values.map(() => 0);
  const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  const ranks = new Array<number>(n).fill(0);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && values[order[j + 1]] === values[order[i]]) j++;
    const avg = (i + j) / 2;
    for (let k = i; k <= j; k++) ranks[order[k]] = avg / (n - 1) - 0.5;
    i = j + 1;
  }
  return ranks;
}

function isMilestone(iteration: number): boolean {
  if (MILESTONE_ITERATIONS.has(iteration)) return true;
  return iteration > 100 && iteration % MILESTONE_LATE_STRIDE === 0;
}

function mergeConfig(base: RL3DConfig, patch: Partial<RL3DConfig>): RL3DConfig {
  const clean = sanitizeRL3DConfigPatch(patch as Partial<Record<keyof RL3DConfig, unknown>>);
  const hidden = clean.hiddenLayers ?? base.hiddenLayers;
  return { ...base, ...clean, hiddenLayers: [hidden[0], hidden[1]] };
}

export class RL3DTrainer {
  private config: RL3DConfig;
  private layerSizes: number[];
  private theta: number[];
  private iteration = 0;
  private totalSteps = 0;
  private champion: PolicyGenome3D;
  private championStale = true;
  private population: PolicyGenome3D[] = [];
  private history: IterationStats3D[] = [];
  private milestones: Array<{ iteration: number; genome: PolicyGenome3D }> = [];
  private obsStats: RunningObsStats;
  private cma: CmaState | null = null;
  private adam: AdamState | null = null;
  private lastSigma: number;

  constructor(config: RL3DConfig) {
    this.config = mergeConfig(DEFAULT_RL3D_CONFIG, config);
    this.layerSizes = getPolicyLayerSizes(this.config.robot, this.config.hiddenLayers);
    this.obsStats = new RunningObsStats(ROBOT_META_3D[this.config.robot].obsDim);
    this.theta = [];
    this.champion = this.makeGenome('init', [], 0);
    this.lastSigma = this.config.sigma;
    this.fullReset();
  }

  // ---------------------------------------------------------------- accessors

  getConfig(): RL3DConfig {
    return { ...this.config, hiddenLayers: [this.config.hiddenLayers[0], this.config.hiddenLayers[1]] };
  }

  getIteration(): number {
    return this.iteration;
  }

  getChampion(): PolicyGenome3D {
    return this.champion;
  }

  getPopulation(): PolicyGenome3D[] {
    return this.population;
  }

  getHistory(): IterationStats3D[] {
    return this.history;
  }

  getMilestones(): Array<{ iteration: number; genome: PolicyGenome3D }> {
    return this.milestones;
  }

  getObsStats(): ObsStatsSnapshot {
    return { count: this.obsStats.getCount(), mean: this.obsStats.getMean(), std: this.obsStats.getStd() };
  }

  getSnapshot(): RL3DTrainerSnapshot {
    return {
      config: this.getConfig(),
      iteration: this.iteration,
      layerSizes: this.layerSizes.slice(),
      paramCount: this.theta.length,
      championStale: this.championStale,
      sigma: this.currentSigma(),
      totalPhysicsSteps: this.totalSteps,
      champion: this.champion,
      population: this.population,
      history: this.history,
      milestones: this.milestones,
      obsStats: this.getObsStats(),
    };
  }

  // ---------------------------------------------------------------- mutation

  updateConfig(patch: Partial<RL3DConfig>): void {
    const next = mergeConfig(this.config, patch);
    const prev = this.config;
    this.config = next;

    const hiddenChanged = next.hiddenLayers[0] !== prev.hiddenLayers[0] || next.hiddenLayers[1] !== prev.hiddenLayers[1];
    if (next.robot !== prev.robot || hiddenChanged) {
      this.layerSizes = getPolicyLayerSizes(next.robot, next.hiddenLayers);
      this.fullReset();
      return;
    }
    if (next.terrain !== prev.terrain || next.gravity !== prev.gravity || next.episodeSeconds !== prev.episodeSeconds) {
      this.championStale = true;
    }
    if (next.algorithm !== prev.algorithm) {
      this.cma = null;
      this.adam = null;
    }
    if (next.sigma !== prev.sigma) this.cma = null;
  }

  /** Replace the search mean with externally supplied weights. Throws RangeError on a weight-count mismatch. */
  injectPolicy(weights: number[], obsMean?: number[], obsStd?: number[]): void {
    const expected = computeParamCount(this.layerSizes);
    if (!Array.isArray(weights) || weights.length !== expected || !weights.every((w) => Number.isFinite(w))) {
      throw new RangeError(`injectPolicy: expected ${expected} finite weights, got ${Array.isArray(weights) ? weights.length : 'non-array'}`);
    }
    this.theta = weights.slice();
    if (obsMean && obsStd) this.obsStats.load(obsMean, obsStd);
    else this.obsStats.reset();
    this.cma = null;
    this.adam = null;
    this.champion = this.makeGenome('injected', this.theta, this.iteration, this.snapshotStats());
    this.championStale = true;
    this.population = this.makeGhostSwarm();
  }

  /** Restore a trained preset (champion, history, milestones, obs stats). Throws RangeError on invalid weights. */
  loadPreset(preset: TrainedPreset3D): void {
    const robot = preset.robot;
    const champ = preset.champion;
    const hidden = preset.config.hiddenLayers ?? (champ.layerSizes.length === 4 ? [champ.layerSizes[1], champ.layerSizes[2]] : this.config.hiddenLayers);
    const nextConfig = mergeConfig(this.config, { ...preset.config, robot, hiddenLayers: [hidden[0], hidden[1]] });
    const layerSizes = getPolicyLayerSizes(nextConfig.robot, nextConfig.hiddenLayers);
    const expected = computeParamCount(layerSizes);
    if (!Array.isArray(champ.weights) || champ.weights.length !== expected || !champ.weights.every((w) => Number.isFinite(w))) {
      throw new RangeError(
        `loadPreset: champion has ${Array.isArray(champ.weights) ? champ.weights.length : 'no'} weights, expected ${expected} for ${nextConfig.robot} ${layerSizes.join('-')}`,
      );
    }

    this.config = nextConfig;
    this.layerSizes = layerSizes;
    this.fullReset();

    this.theta = champ.weights.slice();
    this.champion = cloneGenome({ ...champ, layerSizes: layerSizes.slice() });
    this.championStale = false;
    if (champ.obsMean && champ.obsStd) this.obsStats.load(champ.obsMean, champ.obsStd);
    this.history = preset.history.slice(-MAX_HISTORY);
    this.milestones = preset.milestones.map((m) => ({ iteration: m.iteration, genome: m.genome }));
    const lastHist = this.history.length > 0 ? this.history[this.history.length - 1].iteration : 0;
    this.iteration = Math.max(0, Math.floor(Math.max(champ.iteration, lastHist)));
    this.totalSteps = this.history.reduce((m, h) => Math.max(m, h.elapsedPhysicsSteps), 0);
    this.population = this.makeGhostSwarm();
  }

  // ---------------------------------------------------------------- training

  stepIteration(evaluator: RL3DEvaluator): IterationStats3D {
    this.iteration += 1;
    const it = this.iteration;
    const rng = createRng(this.config.seed).fork(it * 1009 + ALGO_SALT[this.config.algorithm]);
    const stats = this.snapshotStats();
    let stepsThisIter = 0;

    const evaluate = (weights: number[], tag: string): PolicyGenome3D => {
      const genome = this.makeGenome(`${tag}-${it}`, weights, it, stats);
      const res = evaluator(genome, this.config, (obs) => this.obsStats.update(obs));
      genome.returnScore = safeReturn(res.returnScore);
      genome.distance = Number.isFinite(res.distance) ? res.distance : 0;
      genome.meanSpeed = Number.isFinite(res.meanSpeed) ? res.meanSpeed : 0;
      genome.survivedSeconds = Number.isFinite(res.survivedSeconds) ? res.survivedSeconds : 0;
      stepsThisIter += Number.isFinite(res.steps) ? Math.max(0, res.steps) : 0;
      return genome;
    };

    const center = evaluate(this.theta, 'c');
    let evaluated: PolicyGenome3D[];
    switch (this.config.algorithm) {
      case 'sep-cma-es':
        evaluated = this.stepSepCma(rng, evaluate);
        break;
      case 'openai-es':
        evaluated = this.stepOpenAiEs(rng, evaluate);
        break;
      default:
        evaluated = this.stepArs(rng, evaluate);
        break;
    }

    const all = [center, ...evaluated];
    this.population = all;
    this.totalSteps += stepsThisIter;

    let best = all[0];
    for (const g of all) if (g.returnScore > best.returnScore) best = g;
    if (this.championStale || best.returnScore > this.champion.returnScore) {
      this.champion = cloneGenome(best);
      this.championStale = false;
    }

    const returns = all.map((g) => g.returnScore);
    const stat: IterationStats3D = {
      iteration: it,
      bestReturn: best.returnScore,
      meanReturn: mean(returns),
      bestDistance: all.reduce((m, g) => Math.max(m, g.distance), -Infinity),
      meanSpeed: mean(all.map((g) => g.meanSpeed)),
      sigma: this.currentSigma(),
      elapsedPhysicsSteps: this.totalSteps,
      champion: this.champion,
    };
    this.history.push(stat);
    if (this.history.length > MAX_HISTORY) this.history.shift();

    if (isMilestone(it) && this.milestones.length < MAX_MILESTONES && !this.milestones.some((m) => m.iteration === it)) {
      this.milestones.push({ iteration: it, genome: cloneGenome(this.champion) });
    }
    return stat;
  }

  // ---------------------------------------------------------------- algorithms

  /** Augmented Random Search V2-t (Mania et al. 2018). */
  private stepArs(rng: Rng, evaluate: (w: number[], tag: string) => PolicyGenome3D): PolicyGenome3D[] {
    const P = this.theta.length;
    const sigma = this.config.sigma;
    const N = Math.max(1, Math.floor(this.config.populationSize / 2));
    const deltas: Float64Array[] = [];
    const plus: PolicyGenome3D[] = [];
    const minus: PolicyGenome3D[] = [];
    for (let k = 0; k < N; k++) {
      const d = new Float64Array(P);
      for (let i = 0; i < P; i++) d[i] = rng.gaussian();
      deltas.push(d);
      const wp = new Array<number>(P);
      const wm = new Array<number>(P);
      for (let i = 0; i < P; i++) {
        wp[i] = this.theta[i] + sigma * d[i];
        wm[i] = this.theta[i] - sigma * d[i];
      }
      plus.push(evaluate(wp, `p${k}`));
      minus.push(evaluate(wm, `m${k}`));
    }

    const order = deltas.map((_, k) => k).sort((a, b) => {
      const sa = Math.max(plus[a].returnScore, minus[a].returnScore);
      const sb = Math.max(plus[b].returnScore, minus[b].returnScore);
      return sb - sa;
    });
    const b = Math.max(1, Math.min(N, Math.round(this.config.eliteFraction * N)));
    const elite = order.slice(0, b);
    const eliteRewards: number[] = [];
    for (const k of elite) eliteRewards.push(plus[k].returnScore, minus[k].returnScore);
    const sigmaR = Math.max(stdDev(eliteRewards), 1e-6);

    const scale = this.config.learningRate / (b * sigmaR);
    const update = new Float64Array(P);
    for (const k of elite) {
      const diff = plus[k].returnScore - minus[k].returnScore;
      const d = deltas[k];
      for (let i = 0; i < P; i++) update[i] += diff * d[i];
    }
    this.applyStep(update, scale);

    return [...plus, ...minus];
  }

  /** Separable CMA-ES (Ros & Hansen 2008): diagonal covariance with CSA step-size control. */
  private stepSepCma(rng: Rng, evaluate: (w: number[], tag: string) => PolicyGenome3D): PolicyGenome3D[] {
    const n = this.theta.length;
    const lambda = Math.max(4, this.config.populationSize);
    const mu = Math.max(1, Math.floor(lambda / 2));
    const rawW: number[] = [];
    for (let i = 0; i < mu; i++) rawW.push(Math.log(mu + 0.5) - Math.log(i + 1));
    const wSum = rawW.reduce((s, v) => s + v, 0);
    const w = rawW.map((v) => v / wSum);
    const muEff = 1 / w.reduce((s, v) => s + v * v, 0);

    const cs = (muEff + 2) / (n + muEff + 5);
    const ds = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (n + 1)) - 1) + cs;
    const cc = (4 + muEff / n) / (n + 4 + (2 * muEff) / n);
    const sepScale = (n + 2) / 3;
    const c1Full = 2 / ((n + 1.3) * (n + 1.3) + muEff);
    const cmuFull = Math.min(1 - c1Full, (2 * (muEff - 2 + 1 / muEff)) / ((n + 2) * (n + 2) + muEff));
    let c1 = c1Full * sepScale;
    let cmu = cmuFull * sepScale;
    if (c1 + cmu > 0.9) {
      const f = 0.9 / (c1 + cmu);
      c1 *= f;
      cmu *= f;
    }
    const chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));

    if (!this.cma) {
      this.cma = {
        sigmaG: Math.min(SIGMA_MAX, Math.max(SIGMA_MIN, this.config.sigma)),
        c: new Float64Array(n).fill(1),
        ps: new Float64Array(n),
        pc: new Float64Array(n),
        t: 0,
      };
    }
    const st = this.cma;

    const zs: Float64Array[] = [];
    const ys: Float64Array[] = [];
    const genomes: PolicyGenome3D[] = [];
    for (let k = 0; k < lambda; k++) {
      const z = new Float64Array(n);
      const y = new Float64Array(n);
      const x = new Array<number>(n);
      for (let i = 0; i < n; i++) {
        z[i] = rng.gaussian();
        y[i] = Math.sqrt(st.c[i]) * z[i];
        x[i] = this.theta[i] + st.sigmaG * y[i];
      }
      zs.push(z);
      ys.push(y);
      genomes.push(evaluate(x, `s${k}`));
    }

    const order = genomes.map((_, k) => k).sort((a, b) => genomes[b].returnScore - genomes[a].returnScore);
    const yw = new Float64Array(n);
    const zw = new Float64Array(n);
    const y2w = new Float64Array(n);
    for (let r = 0; r < mu; r++) {
      const k = order[r];
      for (let i = 0; i < n; i++) {
        yw[i] += w[r] * ys[k][i];
        zw[i] += w[r] * zs[k][i];
        y2w[i] += w[r] * ys[k][i] * ys[k][i];
      }
    }

    st.t += 1;
    let psNorm2 = 0;
    const psGain = Math.sqrt(cs * (2 - cs) * muEff);
    for (let i = 0; i < n; i++) {
      st.ps[i] = (1 - cs) * st.ps[i] + psGain * zw[i];
      psNorm2 += st.ps[i] * st.ps[i];
    }
    const psNorm = Math.sqrt(psNorm2);
    const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - cs, 2 * st.t)) / chiN < 1.4 + 2 / (n + 1) ? 1 : 0;
    const pcGain = hsig * Math.sqrt(cc * (2 - cc) * muEff);

    for (let i = 0; i < n; i++) {
      const next = this.theta[i] + st.sigmaG * yw[i];
      if (Number.isFinite(next)) this.theta[i] = next;
      st.pc[i] = (1 - cc) * st.pc[i] + pcGain * yw[i];
      st.c[i] =
        (1 - c1 - cmu) * st.c[i] +
        c1 * (st.pc[i] * st.pc[i] + (1 - hsig) * cc * (2 - cc) * st.c[i]) +
        cmu * y2w[i];
    }
    st.sigmaG *= Math.exp((cs / ds) * (psNorm / chiN - 1));

    // Keep every effective per-coordinate std sigmaG * sqrt(C_i) inside [SIGMA_MIN, SIGMA_MAX].
    st.sigmaG = Math.min(SIGMA_MAX, Math.max(SIGMA_MIN, Number.isFinite(st.sigmaG) ? st.sigmaG : this.config.sigma));
    const cLo = (SIGMA_MIN / st.sigmaG) ** 2;
    const cHi = (SIGMA_MAX / st.sigmaG) ** 2;
    for (let i = 0; i < n; i++) {
      const ci = Number.isFinite(st.c[i]) ? st.c[i] : 1;
      st.c[i] = Math.min(cHi, Math.max(cLo, ci));
    }

    return genomes;
  }

  /** OpenAI-ES (Salimans et al. 2017): antithetic sampling, centered ranks, Adam. */
  private stepOpenAiEs(rng: Rng, evaluate: (w: number[], tag: string) => PolicyGenome3D): PolicyGenome3D[] {
    const P = this.theta.length;
    const sigma = this.config.sigma;
    const N = Math.max(1, Math.floor(this.config.populationSize / 2));
    const eps: Float64Array[] = [];
    const plus: PolicyGenome3D[] = [];
    const minus: PolicyGenome3D[] = [];
    for (let k = 0; k < N; k++) {
      const e = new Float64Array(P);
      for (let i = 0; i < P; i++) e[i] = rng.gaussian();
      eps.push(e);
      const wp = new Array<number>(P);
      const wm = new Array<number>(P);
      for (let i = 0; i < P; i++) {
        wp[i] = this.theta[i] + sigma * e[i];
        wm[i] = this.theta[i] - sigma * e[i];
      }
      plus.push(evaluate(wp, `p${k}`));
      minus.push(evaluate(wm, `m${k}`));
    }

    const ranks = centeredRanks([...plus, ...minus].map((g) => g.returnScore));
    const grad = new Float64Array(P);
    for (let k = 0; k < N; k++) {
      const diff = ranks[k] - ranks[N + k];
      const e = eps[k];
      for (let i = 0; i < P; i++) grad[i] += diff * e[i];
    }
    const norm = 1 / (2 * N * sigma);
    for (let i = 0; i < P; i++) grad[i] = grad[i] * norm - ES_L2 * this.theta[i];

    if (!this.adam || this.adam.m.length !== P) {
      this.adam = { m: new Float64Array(P), v: new Float64Array(P), t: 0 };
    }
    const a = this.adam;
    a.t += 1;
    const lr = this.config.learningRate * ADAM_LR_SCALE;
    const bc1 = 1 - Math.pow(ADAM_BETA1, a.t);
    const bc2 = 1 - Math.pow(ADAM_BETA2, a.t);
    for (let i = 0; i < P; i++) {
      a.m[i] = ADAM_BETA1 * a.m[i] + (1 - ADAM_BETA1) * grad[i];
      a.v[i] = ADAM_BETA2 * a.v[i] + (1 - ADAM_BETA2) * grad[i] * grad[i];
      const step = (lr * (a.m[i] / bc1)) / (Math.sqrt(a.v[i] / bc2) + ADAM_EPS);
      if (Number.isFinite(step)) this.theta[i] += step;
    }

    return [...plus, ...minus];
  }

  // ---------------------------------------------------------------- helpers

  private applyStep(update: Float64Array, scale: number): void {
    for (let i = 0; i < this.theta.length; i++) {
      const next = this.theta[i] + scale * update[i];
      if (Number.isFinite(next)) this.theta[i] = next;
    }
  }

  private currentSigma(): number {
    if (this.config.algorithm === 'sep-cma-es' && this.cma) {
      let s = 0;
      for (let i = 0; i < this.cma.c.length; i++) s += this.cma.sigmaG * Math.sqrt(this.cma.c[i]);
      this.lastSigma = s / this.cma.c.length;
    } else {
      this.lastSigma = this.config.sigma;
    }
    return this.lastSigma;
  }

  private snapshotStats(): { mean: number[]; std: number[] } | undefined {
    if (this.obsStats.getCount() < MIN_STATS_SAMPLES) return undefined;
    return { mean: this.obsStats.getMean(), std: this.obsStats.getStd() };
  }

  private makeGenome(
    id: string,
    weights: number[],
    iteration: number,
    stats?: { mean: number[]; std: number[] },
  ): PolicyGenome3D {
    return {
      id: `${this.config.robot}-${this.config.algorithm}-${id}`,
      weights: weights.slice(),
      layerSizes: this.layerSizes.slice(),
      obsMean: stats ? stats.mean.slice() : undefined,
      obsStd: stats ? stats.std.slice() : undefined,
      iteration,
      returnScore: 0,
      distance: 0,
      meanSpeed: 0,
      survivedSeconds: 0,
    };
  }

  /** Tiny-noise copies of the current mean/champion so the viewer has a swarm to show before any training. */
  private makeGhostSwarm(): PolicyGenome3D[] {
    const rng = createRng(this.config.seed).fork(0x6b05);
    const count = Math.max(4, Math.min(16, this.config.populationSize));
    const ghosts: PolicyGenome3D[] = [];
    for (let k = 0; k < count; k++) {
      const g = cloneGenome(this.champion);
      g.id = `${this.config.robot}-ghost-${k}`;
      g.weights = this.theta.map((v) => v + GHOST_NOISE * rng.gaussian());
      ghosts.push(g);
    }
    return ghosts;
  }

  private fullReset(): void {
    const rng = createRng(this.config.seed).fork(0x1217);
    this.theta = createInitialWeights(this.layerSizes, rng);
    this.iteration = 0;
    this.totalSteps = 0;
    this.history = [];
    this.milestones = [];
    this.cma = null;
    this.adam = null;
    this.obsStats = new RunningObsStats(ROBOT_META_3D[this.config.robot].obsDim);
    this.champion = this.makeGenome('init', this.theta, 0);
    this.championStale = true;
    this.population = this.makeGhostSwarm();
  }
}
