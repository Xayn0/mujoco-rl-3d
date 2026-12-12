// @vitest-environment node
// Real MuJoCo 4.1.0 WASM end-to-end checks: headless fast-path parity, baked champion benchmarks,
// and the worker client (in-process fallback + crash / hang recovery through an injected fake worker).
import { statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { MainModule } from '@mujoco/mujoco';
import { forwardPolicy } from '../../rl/policy';
import { TRAINED_PRESETS_3D } from '../../rl/presets';
import {
  DEFAULT_RL3D_CONFIG,
  ROBOT_META_3D,
  type RL3DConfig,
  type RobotId3D,
  type TrainedPreset3D,
} from '../../types/rl3d';
import { evaluateGenomeHeadless } from '../evaluator';
import { loadMujocoModule } from '../mujocoLoader';
import { CONTROL_DT, MujocoRobotEnv } from '../mujocoEnv';
import { RLWorkerClient, type RLWorkerLike } from '../rlWorkerClient';
import { RLWorkerHost, type RLWorkerRequest, type RLWorkerResponse } from '../rlWorkerHost';

const ROBOTS: RobotId3D[] = ['ant3d', 'quadruped3d', 'humanoid3d'];
const BENCHMARKS: Record<RobotId3D, { distance: number; survived: number; margin: number }> = {
  ant3d: { distance: 6.0, survived: 7.9, margin: 3.0 },
  quadruped3d: { distance: 6.0, survived: 7.9, margin: 3.0 },
  humanoid3d: { distance: 3.5, survived: 7.5, margin: 2.0 },
};

let mj: MainModule;
const live: MujocoRobotEnv[] = [];
const makeEnv = (config: RL3DConfig): MujocoRobotEnv => {
  const env = new MujocoRobotEnv(mj, config);
  live.push(env);
  return env;
};
const championActions = (p: TrainedPreset3D, obs: number[]): number[] => {
  const g = p.champion;
  return forwardPolicy(g.weights, g.layerSizes, obs, g.obsMean, g.obsStd).actions;
};
const presetConfig = (p: TrainedPreset3D): RL3DConfig => ({
  ...DEFAULT_RL3D_CONFIG,
  ...p.config,
  robot: p.robot,
  hiddenLayers: p.config.hiddenLayers ?? DEFAULT_RL3D_CONFIG.hiddenLayers,
});

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

beforeAll(async () => {
  mj = await loadMujocoModule();
});

afterAll(() => {
  for (const env of live) env.dispose();
});

describe('stepHeadless fast path', () => {
  it.each(ROBOTS)('%s: step() and stepHeadless() produce identical trajectories', (robot) => {
    const config = { ...DEFAULT_RL3D_CONFIG, robot };
    const full = makeEnv(config);
    const fast = makeEnv(config);
    const obsFull = full.reset();
    const obsFast = fast.reset();
    expect(obsFast).toEqual(obsFull);

    const actDim = ROBOT_META_3D[robot].actDim;
    const rand = mulberry32(777 + robot.length);
    let fastReturn = 0;
    for (let s = 0; s < 400; s++) {
      // Smooth periodic drive plus noise, ramping up so trajectories cover both walking and falling.
      const gain = Math.min(1.5, 0.2 + s / 200);
      const actions = Array.from({ length: actDim }, (_, i) => gain * (Math.sin(s * 0.18 + i * 1.3) + 0.4 * (rand() * 2 - 1)));
      const a = full.step(actions);
      const b = fast.stepHeadless(actions);
      fastReturn += b.reward;
      expect(b.done).toBe(a.done);
      expect(Math.abs(b.reward - a.reward)).toBeLessThanOrEqual(1e-9);
      expect(Math.abs(b.distance - a.frame.distance)).toBeLessThanOrEqual(1e-9);
      expect(Math.abs(fastReturn - a.frame.returnScore)).toBeLessThanOrEqual(1e-9);
      expect(fast.isAlive).toBe(a.frame.alive);
      expect(b.obs).toHaveLength(a.frame.observations.length);
      b.obs.forEach((v, i) => expect(Math.abs(v - a.frame.observations[i])).toBeLessThanOrEqual(1e-9));
    }
    // A snapshot frame of the headless env equals the fully rendered frame.
    const frame = fast.getCurrentFrame();
    const ref = full.getCurrentFrame();
    expect(frame.step).toBe(ref.step);
    expect(Math.abs(frame.returnScore - ref.returnScore)).toBeLessThanOrEqual(1e-9);
    expect(Array.from(frame.geomPositions)).toEqual(Array.from(ref.geomPositions));
    expect(frame.actuatorTorques).toEqual(ref.actuatorTorques);
  });

  it.each(ROBOTS)('%s: getCurrentFrame() renders frame 0 right after reset() without advancing physics', (robot) => {
    const env = makeEnv({ ...DEFAULT_RL3D_CONFIG, robot });
    env.stepHeadless(new Array(ROBOT_META_3D[robot].actDim).fill(0.5));
    const obs = env.reset();
    const frame = env.getCurrentFrame();
    expect(frame.time).toBe(0);
    expect(frame.step).toBe(0);
    expect(frame.alive).toBe(true);
    expect(frame.distance).toBe(0);
    expect(frame.returnScore).toBe(0);
    expect(frame.observations).toEqual(obs);
    expect(frame.nnActions).toEqual(new Array(ROBOT_META_3D[robot].actDim).fill(0));
    expect(frame.geomPositions).toHaveLength(env.ngeom * 3);
    expect(Array.from(frame.geomQuaternions).every(Number.isFinite)).toBe(true);
    // Robots spawn a few cm above the floor, so frame 0 may legitimately have no ground contacts yet.
    expect(frame.contactForces.every((c) => [...c.pos, ...c.force].every(Number.isFinite))).toBe(true);
    expect(frame.footPositions.every((p) => p[2] > 0)).toBe(true);
    // Calling it twice is a pure read.
    expect(env.getCurrentFrame().torsoPos).toEqual(frame.torsoPos);
    expect(env.time).toBe(0);
  });

  it('evaluateGenomeHeadless matches a manual full-frame step() rollout', () => {
    const preset = TRAINED_PRESETS_3D.quadruped3d;
    const config = presetConfig(preset);
    const env = makeEnv(config);
    const fast = evaluateGenomeHeadless(env, preset.champion, config);
    const ref = makeEnv(config);
    let obs = ref.reset();
    let steps = 0;
    let distance = 0;
    let ret = 0;
    const max = Math.round(config.episodeSeconds / CONTROL_DT);
    while (steps < max) {
      const r = ref.step(championActions(preset, obs));
      ret += r.reward;
      distance = r.frame.distance;
      obs = r.frame.observations;
      steps++;
      if (r.done) break;
    }
    expect(fast.steps).toBe(steps);
    expect(fast.distance).toBeCloseTo(distance, 9);
    expect(fast.returnScore).toBeCloseTo(ret, 9);
    expect(fast.survivedSeconds).toBeCloseTo(steps * CONTROL_DT, 9);
  });
});

describe('baked TRAINED_PRESETS_3D champions (real MuJoCo re-evaluation, 8 s)', () => {
  it('presets.ts stays compact and stores 4-decimal weights', () => {
    const path = fileURLToPath(new URL('../../rl/presets.ts', import.meta.url));
    expect(statSync(path).size).toBeLessThan(250 * 1024);
    for (const robot of ROBOTS) {
      const p = TRAINED_PRESETS_3D[robot];
      expect(p.robot).toBe(robot);
      expect(p.milestones.length).toBeGreaterThanOrEqual(3);
      expect(p.milestones.length).toBeLessThanOrEqual(5);
      expect(p.history.length).toBeGreaterThan(10);
      expect(p.milestones[p.milestones.length - 1].genome).toBe(p.champion);
      expect(p.champion.weights.every((w) => Math.abs(w * 1e4 - Math.round(w * 1e4)) < 1e-6)).toBe(true);
      expect(p.champion.obsMean).toHaveLength(ROBOT_META_3D[robot].obsDim);
      expect(p.champion.obsStd).toHaveLength(ROBOT_META_3D[robot].obsDim);
    }
  });

  it.each(ROBOTS)('%s champion walks forward upright and decisively beats its Gen-1 baseline', (robot) => {
    const preset = TRAINED_PRESETS_3D[robot];
    const bench = BENCHMARKS[robot];
    const config = presetConfig(preset);
    expect(config.terrain).toBe('flat');
    expect(config.episodeSeconds).toBe(8);
    expect(config.gravity).toBeCloseTo(9.81, 9);
    const env = makeEnv(config);

    const champ = evaluateGenomeHeadless(env, preset.champion, config);
    const again = evaluateGenomeHeadless(env, preset.champion, config);
    const base = evaluateGenomeHeadless(env, preset.baseline, config);

    // Deterministic replay, and the stored metrics are exactly what the real env measures.
    expect(again).toEqual(champ);
    expect(champ.distance).toBeCloseTo(preset.champion.distance, 3);
    expect(champ.survivedSeconds).toBeCloseTo(preset.champion.survivedSeconds, 3);
    expect(base.distance).toBeCloseTo(preset.baseline.distance, 3);

    expect(champ.distance).toBeGreaterThanOrEqual(bench.distance);
    expect(champ.survivedSeconds).toBeGreaterThanOrEqual(bench.survived);
    expect(champ.distance - base.distance).toBeGreaterThanOrEqual(bench.margin);
    expect(champ.returnScore).toBeGreaterThan(base.returnScore);
    console.log(
      `[bench] ${robot}: baseline ${base.distance.toFixed(2)} m / ${base.survivedSeconds.toFixed(2)} s / R=${base.returnScore.toFixed(1)} -> champion ${champ.distance.toFixed(2)} m / ${champ.meanSpeed.toFixed(2)} m/s / ${champ.survivedSeconds.toFixed(2)} s / R=${champ.returnScore.toFixed(1)}`,
    );
  });

  it('the full render path agrees with the headless benchmark for every champion', () => {
    for (const robot of ROBOTS) {
      const preset = TRAINED_PRESETS_3D[robot];
      const config = presetConfig(preset);
      const env = makeEnv(config);
      let obs = env.reset();
      let last = env.getCurrentFrame();
      for (let s = 0; s < Math.round(config.episodeSeconds / CONTROL_DT); s++) {
        const r = env.step(championActions(preset, obs));
        obs = r.frame.observations;
        last = r.frame;
        if (r.done) break;
      }
      expect(last.step * CONTROL_DT).toBeCloseTo(preset.champion.survivedSeconds, 6);
      expect(last.distance).toBeCloseTo(preset.champion.distance, 3);
      if (last.alive) {
        // Upright at the finish line.
        const [, qx, qy] = last.torsoQuat;
        expect(1 - 2 * (qx * qx + qy * qy)).toBeGreaterThan(0.8);
      }
    }
  });
});

/** Structured-clone message passing around a real RLWorkerHost, with injectable failure modes. */
class FakeWorker implements RLWorkerLike {
  onmessage: ((event: MessageEvent<RLWorkerResponse>) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  onmessageerror: ((event: MessageEvent) => void) | null = null;
  terminated = false;
  readonly received: RLWorkerRequest[] = [];
  private readonly host = new RLWorkerHost();

  constructor(private readonly mode: 'ok' | 'hang' | 'crash') {}

  postMessage(req: RLWorkerRequest): void {
    if (this.terminated) return;
    this.received.push(structuredClone(req));
    if (this.mode === 'hang') return;
    if (this.mode === 'crash') {
      setTimeout(() => this.onerror?.({ message: 'simulated WASM abort', preventDefault() {} } as ErrorEvent), 0);
      return;
    }
    void this.host.dispatch(structuredClone(req), (msg) => {
      const copy = structuredClone(msg);
      setTimeout(() => {
        if (!this.terminated) this.onmessage?.({ data: copy } as MessageEvent<RLWorkerResponse>);
      }, 0);
    });
  }

  terminate(): void {
    this.terminated = true;
  }
}

describe('RLWorkerClient', () => {
  it('runs init -> loadPreset -> stepIteration -> updateConfig -> dispose in-process (no Worker global)', async () => {
    expect(typeof Worker).toBe('undefined');
    const client = new RLWorkerClient();
    const preset = TRAINED_PRESETS_3D.quadruped3d;
    try {
      const init = await client.init({ ...DEFAULT_RL3D_CONFIG, robot: 'quadruped3d' });
      expect(client.usesWorker).toBe(false);
      expect(init.snapshot.config.robot).toBe('quadruped3d');
      expect(init.snapshot.iteration).toBe(0);

      const loaded = await client.loadPreset(preset);
      expect(loaded.snapshot.champion.weights).toEqual(preset.champion.weights);
      expect(loaded.snapshot.champion.distance).toBe(preset.champion.distance);
      expect(loaded.snapshot.championStale).toBe(false);
      const startIt = loaded.snapshot.iteration;

      const step = await client.stepIteration();
      expect(step.stats.iteration).toBe(startIt + 1);
      expect(step.snapshot.iteration).toBe(startIt + 1);
      expect(Number.isFinite(step.stats.bestReturn)).toBe(true);
      // The pre-trained search mean is evaluated first, so the champion can only stay or improve.
      expect(step.snapshot.champion.returnScore).toBeGreaterThanOrEqual(preset.champion.returnScore - 1e-6);
      expect(step.snapshot.totalPhysicsSteps).toBeGreaterThan(0);

      const updated = await client.updateConfig({ terrain: 'bumps', populationSize: 6 });
      expect(updated.snapshot.config.terrain).toBe('bumps');
      expect(updated.snapshot.config.populationSize).toBe(6);
      expect(updated.snapshot.championStale).toBe(true);

      const progress: number[] = [];
      const burst = await client.stepBurst(2, (p) => progress.push(p.completed));
      expect(burst.history.map((h) => h.iteration)).toEqual([startIt + 2, startIt + 3]);
      expect(progress).toEqual([1, 2]);
    } finally {
      await expect(client.dispose()).resolves.toEqual({ ok: true });
    }
  }, 120_000);

  it('rejects a hung worker on timeout, then transparently recreates and re-initializes it', async () => {
    const workers: FakeWorker[] = [];
    const modes: Array<'hang' | 'crash' | 'ok'> = ['hang', 'crash', 'ok'];
    const client = new RLWorkerClient({
      createWorker: () => {
        const w = new FakeWorker(modes[Math.min(workers.length, modes.length - 1)]);
        workers.push(w);
        return w;
      },
      // Fake workers share this thread, so leave room for a cold env build inside a request.
      timeoutMs: 1500,
      burstTimeoutMs: 1500,
    });
    const config: RL3DConfig = { ...DEFAULT_RL3D_CONFIG, robot: 'ant3d', populationSize: 4, episodeSeconds: 2 };

    await expect(client.init(config)).rejects.toThrow(/timed out/);
    expect(workers[0].terminated).toBe(true);

    await expect(client.stepIteration()).rejects.toThrow(/crashed: simulated WASM abort/);
    expect(workers[1].terminated).toBe(true);

    const step = await client.stepIteration();
    expect(client.usesWorker).toBe(true);
    expect(workers[2].terminated).toBe(false);
    expect(workers).toHaveLength(3);
    expect(workers[2].received.map((r) => r.type)).toEqual(['init', 'updateConfig', 'stepIteration']);
    expect(step.snapshot.config.robot).toBe('ant3d');
    expect(step.snapshot.config.episodeSeconds).toBe(2);
    expect(step.snapshot.config.populationSize).toBe(4);
    expect(step.stats.iteration).toBe(1);

    await expect(client.dispose()).resolves.toEqual({ ok: true });
    expect(workers[2].terminated).toBe(true);
  }, 60_000);

  it('createAbortable resolves to null when shouldAbort returns true', async () => {
    const env = await MujocoRobotEnv.createAbortable(DEFAULT_RL3D_CONFIG, () => true);
    expect(env).toBeNull();
  });

  it('dispose terminates a hanging worker immediately without waiting for timeout', async () => {
    const hangWorker = new FakeWorker('hang');
    const client = new RLWorkerClient({
      createWorker: () => hangWorker,
      timeoutMs: 30_000,
      burstTimeoutMs: 60_000,
    });
    const pendingInit = client.init(DEFAULT_RL3D_CONFIG).then(
      () => null,
      (err: Error) => err,
    );
    await new Promise((r) => setTimeout(r, 10));
    expect(hangWorker.received.map((r) => r.type)).toEqual(['init']);
    const t0 = Date.now();
    await expect(client.dispose()).resolves.toEqual({ ok: true });
    expect(Date.now() - t0).toBeLessThan(500);
    expect(hangWorker.terminated).toBe(true);
    expect(hangWorker.received.map((r) => r.type)).toEqual(['init']);
    const rejected = await pendingInit;
    expect(rejected).toBeInstanceOf(Error);
    expect((rejected as Error).message).toMatch(/disposed/i);
  });

  it('preserves FIFO order when init and loadPreset are queued back-to-back on cold boot', async () => {
    const workers: FakeWorker[] = [];
    const client = new RLWorkerClient({
      createWorker: () => {
        const w = new FakeWorker('ok');
        workers.push(w);
        return w;
      },
    });
    try {
      const preset = TRAINED_PRESETS_3D.quadruped3d;
      const expectedIter = Math.max(
        preset.champion.iteration,
        preset.history[preset.history.length - 1]?.iteration ?? 0,
      );
      const [initRes, loadRes] = await Promise.all([
        client.init(DEFAULT_RL3D_CONFIG),
        client.loadPreset(preset),
      ]);
      expect(initRes.snapshot.iteration).toBe(0);
      expect(loadRes.snapshot.iteration).toBe(expectedIter);
      expect(workers[0].received.map((r) => r.type)).toEqual(['init', 'loadPreset']);
      const burst = await client.stepBurst(1);
      expect(burst.snapshot.iteration).toBe(expectedIter + 1);
    } finally {
      await client.dispose();
    }
  }, 60_000);
});
