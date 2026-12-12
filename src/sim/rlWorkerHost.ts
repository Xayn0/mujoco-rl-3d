import { RL3DTrainer, type RL3DTrainerSnapshot } from '../rl/trainers';
import {
  DEFAULT_RL3D_CONFIG,
  type IterationStats3D,
  type RL3DConfig,
  type TrainedPreset3D,
} from '../types/rl3d';
import { evaluateGenomeHeadless } from './evaluator';
import { MujocoRobotEnv } from './mujocoEnv';

/** Upper bound on iterations accepted by a single stepBurst request. */
export const MAX_BURST_ITERATIONS = 1000;

export type RLWorkerRequest =
  | { id: number; type: 'init'; config: RL3DConfig }
  | { id: number; type: 'updateConfig'; patch: Partial<RL3DConfig> }
  | { id: number; type: 'stepIteration' }
  | { id: number; type: 'stepBurst'; count: number }
  | { id: number; type: 'loadPreset'; preset: TrainedPreset3D }
  | { id: number; type: 'injectPolicy'; weights: number[]; obsMean?: number[]; obsStd?: number[] }
  | { id: number; type: 'reset'; config?: Partial<RL3DConfig> }
  | { id: number; type: 'dispose' };

export type RLWorkerRequestType = RLWorkerRequest['type'];

export interface SnapshotResult {
  snapshot: RL3DTrainerSnapshot;
}
export interface StepResult {
  stats: IterationStats3D;
  snapshot: RL3DTrainerSnapshot;
}
export interface BurstResult {
  history: IterationStats3D[];
  snapshot: RL3DTrainerSnapshot;
}

export interface RLWorkerResultMap {
  init: SnapshotResult;
  updateConfig: SnapshotResult;
  stepIteration: StepResult;
  stepBurst: BurstResult;
  loadPreset: SnapshotResult;
  injectPolicy: SnapshotResult;
  reset: SnapshotResult;
  dispose: { ok: true };
}

export interface RLWorkerProgress {
  type: 'progress';
  id: number;
  completed: number;
  total: number;
  stats: IterationStats3D;
}

export type RLWorkerResponse =
  | { type: 'result'; id: number; ok: true; result: RLWorkerResultMap[RLWorkerRequestType] }
  | { type: 'result'; id: number; ok: false; error: string }
  | RLWorkerProgress;

const envKey = (c: RL3DConfig): string => `${c.robot}:${c.terrain}:${c.gravity}`;

const yieldToEventLoop = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * Owns one RL3DTrainer plus one cached MujocoRobotEnv and executes typed RPC requests.
 * Runs inside the WebWorker (rlWorker.ts) and, unchanged, as RLWorkerClient's in-process fallback.
 * Requests are serialized so a long stepBurst can never interleave with a config change.
 */
export class RLWorkerHost {
  private trainer: RL3DTrainer | null = null;
  private env: MujocoRobotEnv | null = null;
  private key = '';
  private queue: Promise<unknown> = Promise.resolve();

  /** Queue `req`; resolves with the response message to post back. Never rejects. */
  dispatch(req: RLWorkerRequest, post: (msg: RLWorkerResponse) => void): Promise<void> {
    const run = async (): Promise<void> => {
      try {
        const result = await this.handle(req, post);
        post({ type: 'result', id: req.id, ok: true, result });
      } catch (err) {
        post({ type: 'result', id: req.id, ok: false, error: err instanceof Error ? err.message : String(err) });
      }
    };
    const next = this.queue.then(run, run);
    this.queue = next;
    return next;
  }

  private async handle(
    req: RLWorkerRequest,
    post: (msg: RLWorkerResponse) => void,
  ): Promise<RLWorkerResultMap[RLWorkerRequestType]> {
    switch (req.type) {
      case 'init': {
        this.trainer = new RL3DTrainer(req.config);
        await this.syncEnv();
        return this.snapshot();
      }
      case 'updateConfig': {
        this.requireTrainer().updateConfig(req.patch ?? {});
        await this.syncEnv();
        return this.snapshot();
      }
      case 'stepIteration': {
        const trainer = this.requireTrainer();
        const env = await this.syncEnv();
        const stats = trainer.stepIteration((g, c, onObs) => evaluateGenomeHeadless(env, g, c, onObs));
        return { stats, snapshot: trainer.getSnapshot() };
      }
      case 'stepBurst': {
        const trainer = this.requireTrainer();
        const total = Math.max(1, Math.min(MAX_BURST_ITERATIONS, Math.floor(Number(req.count) || 1)));
        const history: IterationStats3D[] = [];
        for (let i = 0; i < total; i++) {
          const env = await this.syncEnv();
          const stats = trainer.stepIteration((g, c, onObs) => evaluateGenomeHeadless(env, g, c, onObs));
          history.push(stats);
          post({ type: 'progress', id: req.id, completed: i + 1, total, stats });
          if (i + 1 < total) await yieldToEventLoop();
        }
        return { history, snapshot: trainer.getSnapshot() };
      }
      case 'loadPreset': {
        if (!this.trainer) this.trainer = new RL3DTrainer({ ...DEFAULT_RL3D_CONFIG, ...req.preset.config, robot: req.preset.robot });
        this.trainer.loadPreset(req.preset);
        await this.syncEnv();
        return this.snapshot();
      }
      case 'injectPolicy': {
        this.requireTrainer().injectPolicy(req.weights, req.obsMean, req.obsStd);
        return this.snapshot();
      }
      case 'reset': {
        const base = this.trainer ? this.trainer.getConfig() : DEFAULT_RL3D_CONFIG;
        this.trainer = new RL3DTrainer({ ...base, ...(req.config ?? {}) });
        await this.syncEnv();
        return this.snapshot();
      }
      case 'dispose': {
        this.disposeEnv();
        this.trainer = null;
        return { ok: true };
      }
      default: {
        const unknown: { type?: unknown } = req;
        throw new Error(`Unknown RL worker request: ${String(unknown.type)}`);
      }
    }
  }

  private requireTrainer(): RL3DTrainer {
    if (!this.trainer) throw new Error('RL worker not initialized: call init(config) first');
    return this.trainer;
  }

  private snapshot(): SnapshotResult {
    return { snapshot: this.requireTrainer().getSnapshot() };
  }

  /** Ensures the cached env matches the trainer's robot/terrain/gravity, disposing a stale one. */
  private async syncEnv(): Promise<MujocoRobotEnv> {
    const config = this.requireTrainer().getConfig();
    const key = envKey(config);
    if (this.env && this.key === key) return this.env;
    this.disposeEnv();
    this.env = await MujocoRobotEnv.create(config);
    this.key = key;
    return this.env;
  }

  private disposeEnv(): void {
    this.env?.dispose();
    this.env = null;
    this.key = '';
  }
}
