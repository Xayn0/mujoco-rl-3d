import type { RL3DTrainerSnapshot } from '../rl/trainers';
import type { IterationStats3D, RL3DConfig, TrainedPreset3D } from '../types/rl3d';
import type {
  BurstResult,
  RLWorkerHost,
  RLWorkerProgress,
  RLWorkerRequest,
  RLWorkerRequestType,
  RLWorkerResponse,
  RLWorkerResultMap,
  SnapshotResult,
  StepResult,
} from './rlWorkerHost';

export const RL_WORKER_TIMEOUT_MS = 60_000;
export const RL_WORKER_BURST_TIMEOUT_MS = 180_000;

/** Minimal Worker surface the client relies on (lets tests inject fakes). */
export interface RLWorkerLike {
  postMessage(message: RLWorkerRequest): void;
  terminate(): void;
  onmessage: ((event: MessageEvent<RLWorkerResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror?: ((event: MessageEvent) => void) | null;
}

export interface RLWorkerClientOptions {
  /** Returns a fresh worker, or null to run in-process. Defaults to the bundled module worker when available. */
  createWorker?: () => RLWorkerLike | null;
  timeoutMs?: number;
  burstTimeoutMs?: number;
}

type ProgressHandler = (progress: { completed: number; total: number; stats: IterationStats3D }) => void;

interface Pending {
  type: RLWorkerRequestType;
  timeoutMs: number;
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  timer: ReturnType<typeof setTimeout> | null;
  onProgress?: ProgressHandler;
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
type RequestBody = DistributiveOmit<RLWorkerRequest, 'id'>;

function defaultWorkerFactory(): RLWorkerLike | null {
  if (typeof Worker === 'undefined') return null;
  return new Worker(new URL('./rlWorker.ts', import.meta.url), { type: 'module' }) as unknown as RLWorkerLike;
}

/**
 * Promise RPC client for the MuJoCo RL WebWorker.
 * - Per-request timeouts (60 s, 180 s for stepBurst) measure worker silence: every message from the
 *   worker (results, stepBurst progress) re-arms them, so calls queued behind a long healthy burst
 *   survive while a hung worker is still detected. A timeout or crash rejects every pending call,
 *   terminates the dead worker, and the next call transparently boots a new one and replays the
 *   last config / preset / policy.
 * - Without `Worker` (Node, jsdom) the same RLWorkerHost runs in-process.
 */
export class RLWorkerClient {
  private readonly createWorker: () => RLWorkerLike | null;
  private readonly timeoutMs: number;
  private readonly burstTimeoutMs: number;

  private worker: RLWorkerLike | null = null;
  private host: RLWorkerHost | null = null;
  private nextId = 1;
  private readonly pending = new Map<number, Pending>();
  private recovering: Promise<void> | null = null;
  private needsRecovery = false;

  private lastConfig: RL3DConfig | null = null;
  private lastPreset: TrainedPreset3D | null = null;
  private lastPolicy: { weights: number[]; obsMean?: number[]; obsStd?: number[] } | null = null;

  constructor(options: RLWorkerClientOptions = {}) {
    this.createWorker = options.createWorker ?? defaultWorkerFactory;
    this.timeoutMs = options.timeoutMs ?? RL_WORKER_TIMEOUT_MS;
    this.burstTimeoutMs = options.burstTimeoutMs ?? RL_WORKER_BURST_TIMEOUT_MS;
  }

  /** True when requests run in a real WebWorker (false for the in-process fallback or before first use). */
  get usesWorker(): boolean {
    return this.worker !== null;
  }

  async init(config: RL3DConfig): Promise<SnapshotResult> {
    // A fresh init supersedes any pending crash replay.
    this.needsRecovery = false;
    this.lastPreset = null;
    this.lastPolicy = null;
    this.lastConfig = { ...config, hiddenLayers: [config.hiddenLayers[0], config.hiddenLayers[1]] };
    return this.track(await this.call({ type: 'init', config }));
  }

  async updateConfig(patch: Partial<RL3DConfig>): Promise<SnapshotResult> {
    return this.track(await this.call({ type: 'updateConfig', patch }));
  }

  async stepIteration(): Promise<StepResult> {
    return this.track(await this.call({ type: 'stepIteration' }));
  }

  async stepBurst(count: number, onProgress?: ProgressHandler): Promise<BurstResult> {
    return this.track(await this.call({ type: 'stepBurst', count }, onProgress));
  }

  async loadPreset(preset: TrainedPreset3D): Promise<SnapshotResult> {
    const res = this.track(await this.call({ type: 'loadPreset', preset }));
    this.lastPreset = preset;
    this.lastPolicy = null;
    return res;
  }

  async injectPolicy(weights: number[], obsMean?: number[], obsStd?: number[]): Promise<SnapshotResult> {
    const res = this.track(await this.call({ type: 'injectPolicy', weights, obsMean, obsStd }));
    this.lastPolicy = { weights: weights.slice(), obsMean: obsMean?.slice(), obsStd: obsStd?.slice() };
    return res;
  }

  async reset(config?: Partial<RL3DConfig>): Promise<SnapshotResult> {
    const res = this.track(await this.call({ type: 'reset', config }));
    this.lastPreset = null;
    this.lastPolicy = null;
    return res;
  }

  /** Frees the worker's MuJoCo env and terminates the worker. The client can be re-used via init(). */
  async dispose(): Promise<{ ok: true }> {
    let result: { ok: true } = { ok: true };
    if (this.worker) {
      this.teardownWorker(new Error('RLWorkerClient disposed'));
      this.host = null;
    } else if (this.host) {
      try {
        result = await this.call({ type: 'dispose' }, undefined, false);
      } finally {
        this.teardownWorker(new Error('RLWorkerClient disposed'));
        this.host = null;
      }
    }
    this.lastConfig = null;
    this.lastPreset = null;
    this.lastPolicy = null;
    this.needsRecovery = false;
    return result;
  }

  // ---------------------------------------------------------------- internals

  /** Records the state needed to rebuild an equivalent trainer after a worker crash. */
  private track<T extends { snapshot: RL3DTrainerSnapshot }>(res: T): T {
    const next = res.snapshot.config;
    const prev = this.lastConfig;
    if (
      prev &&
      (prev.robot !== next.robot ||
        prev.hiddenLayers[0] !== next.hiddenLayers[0] ||
        prev.hiddenLayers[1] !== next.hiddenLayers[1])
    ) {
      // The trainer fully reset: earlier presets / policies no longer apply.
      this.lastPreset = null;
      this.lastPolicy = null;
    }
    this.lastConfig = next;
    const champ = res.snapshot.champion;
    if (res.snapshot.iteration > 0 && !res.snapshot.championStale && champ.weights.length === res.snapshot.paramCount) {
      this.lastPolicy = { weights: champ.weights.slice(), obsMean: champ.obsMean?.slice(), obsStd: champ.obsStd?.slice() };
    }
    return res;
  }

  private async call<K extends RLWorkerRequestType>(
    body: Extract<RequestBody, { type: K }>,
    onProgress?: ProgressHandler,
    recover = true,
  ): Promise<RLWorkerResultMap[K]> {
    if (recover) await this.ensureReady();
    return this.send(body, onProgress) as Promise<RLWorkerResultMap[K]>;
  }

  private ensureReady(): Promise<void> {
    if (this.recovering) return this.recovering;
    if ((this.worker || this.host) && !this.needsRecovery) {
      return Promise.resolve();
    }
    this.recovering = this.boot().finally(() => {
      this.recovering = null;
    });
    return this.recovering;
  }

  /** Spawns a worker (or in-process host) and replays the last known trainer state after a crash. */
  private async boot(): Promise<void> {
    if (!this.worker && !this.host) {
      const worker = this.createWorker();
      if (worker) this.attachWorker(worker);
      else {
        const { RLWorkerHost } = await import('./rlWorkerHost');
        this.host = new RLWorkerHost();
      }
    }
    if (!this.needsRecovery) return;
    this.needsRecovery = false;
    const config = this.lastConfig;
    if (!config) return;
    const preset = this.lastPreset;
    const policy = this.lastPolicy;
    await this.send({ type: 'init', config });
    if (preset && preset.robot === config.robot) await this.send({ type: 'loadPreset', preset });
    if (policy) {
      try {
        await this.send({ type: 'injectPolicy', ...policy });
      } catch {
        // Shape mismatch (e.g. hidden sizes changed): keep the fresh trainer.
      }
    }
    await this.send({ type: 'updateConfig', patch: config });
  }

  private attachWorker(worker: RLWorkerLike): void {
    this.worker = worker;
    worker.onmessage = (event) => {
      if (this.worker !== worker) return;
      for (const entry of this.pending.values()) this.armTimer(entry);
      this.onResponse(event.data);
    };
    worker.onerror = (event) => {
      event?.preventDefault?.();
      if (this.worker === worker) this.fail(new Error(`RL worker crashed: ${event?.message || 'unknown error'}`));
    };
    worker.onmessageerror = () => {
      if (this.worker === worker) this.fail(new Error('RL worker sent an undecodable message'));
    };
  }

  private send(body: RequestBody, onProgress?: ProgressHandler): Promise<unknown> {
    const id = this.nextId++;
    const req = { ...body, id } as RLWorkerRequest;
    return new Promise<unknown>((resolve, reject) => {
      const timeoutMs = req.type === 'stepBurst' ? this.burstTimeoutMs : this.timeoutMs;
      const entry: Pending = { type: req.type, timeoutMs, resolve, reject, timer: null, onProgress };
      this.pending.set(id, entry);
      if (this.worker) {
        this.armTimer(entry);
        try {
          this.worker.postMessage(req);
        } catch (err) {
          this.fail(err instanceof Error ? err : new Error(String(err)));
        }
      } else if (this.host) {
        void this.host.dispatch(req, (msg) => this.onResponse(msg));
      } else {
        this.pending.delete(id);
        reject(new Error('RL worker is not running'));
      }
    });
  }

  private armTimer(entry: Pending): void {
    if (entry.timer) clearTimeout(entry.timer);
    entry.timer = setTimeout(() => {
      this.fail(new Error(`RL worker request '${entry.type}' timed out after ${entry.timeoutMs} ms without a response`));
    }, entry.timeoutMs);
  }

  private onResponse(msg: RLWorkerResponse): void {
    if (!msg || typeof msg !== 'object') return;
    const entry = this.pending.get(msg.id);
    if (!entry) return;
    if (msg.type === 'progress') {
      const p = msg as RLWorkerProgress;
      try {
        entry.onProgress?.({ completed: p.completed, total: p.total, stats: p.stats });
      } catch {
        // A throwing UI callback must not kill the RPC.
      }
      return;
    }
    this.pending.delete(msg.id);
    if (entry.timer) clearTimeout(entry.timer);
    if (msg.ok) entry.resolve(msg.result);
    else entry.reject(new Error(msg.error));
  }

  /** Worker died or hung: reject everything in flight and schedule a rebuild on the next call. */
  private fail(err: Error): void {
    this.teardownWorker(err);
    this.needsRecovery = this.lastConfig !== null;
  }

  private teardownWorker(err: Error): void {
    const worker = this.worker;
    this.worker = null;
    if (worker) {
      worker.onmessage = null;
      worker.onerror = null;
      worker.onmessageerror = null;
      try {
        worker.terminate();
      } catch {
        // Already gone.
      }
    }
    for (const [id, entry] of this.pending) {
      if (entry.timer) clearTimeout(entry.timer);
      this.pending.delete(id);
      entry.reject(err);
    }
  }
}
