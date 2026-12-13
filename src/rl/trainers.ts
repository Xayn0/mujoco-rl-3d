import {
  DEFAULT_RL3D_CONFIG,
  ROBOT_META_3D,
  type IterationStats3D,
  type PolicyGenome3D,
  type RL3DConfig,
  type TrainedPreset3D,
} from '../types/rl3d';
import { arsStep } from './algorithms/ars';
import { mean } from './algorithms/common';
import { openAiEsStep, type AdamState } from './algorithms/openaiEs';
import { meanEffectiveSigma, sepCmaStep, type CmaState } from './algorithms/sepCmaEs';
import { computeParamCount, createInitialWeights, getPolicyLayerSizes, RunningObsStats } from './policy';
import { createRng } from './prng';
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

const ALGO_SALT: Record<RL3DConfig['algorithm'], number> = { ars: 101, 'sep-cma-es': 202, 'openai-es': 303 };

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
      case 'sep-cma-es': {
        const res = sepCmaStep(this.theta, this.config, rng, evaluate, this.cma);
        this.cma = res.state;
        evaluated = res.genomes;
        break;
      }
      case 'openai-es': {
        const res = openAiEsStep(this.theta, this.config, rng, evaluate, this.adam);
        this.adam = res.adam;
        evaluated = res.genomes;
        break;
      }
      default:
        evaluated = arsStep(this.theta, this.config, rng, evaluate);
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

  // ---------------------------------------------------------------- helpers

  private currentSigma(): number {
    if (this.config.algorithm === 'sep-cma-es' && this.cma) {
      this.lastSigma = meanEffectiveSigma(this.cma);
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
