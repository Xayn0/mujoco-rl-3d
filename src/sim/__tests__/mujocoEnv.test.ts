// @vitest-environment node
// Emscripten treats any global `window` (jsdom) as a browser, so the real WASM runs in plain Node here.
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { MainModule } from '@mujoco/mujoco';
import {
  DEFAULT_RL3D_CONFIG,
  ROBOT_META_3D,
  type RL3DConfig,
  type RobotId3D,
  type SimFrame3D,
  type Terrain3DId,
} from '../../types/rl3d';
import { TERRAIN_OBSTACLE_COUNT, buildRobotMjcfXml } from '../mjcfModels';
import { loadMujocoModule } from '../mujocoLoader';
import { CONTROL_DT, MujocoRobotEnv } from '../mujocoEnv';

const ROBOTS: RobotId3D[] = ['ant3d', 'quadruped3d', 'humanoid3d'];
const TERRAINS: Terrain3DId[] = ['flat', 'bumps', 'blocks', 'ramps', 'slalom'];
const EXPECTED_FEET: Record<RobotId3D, number> = { ant3d: 4, quadruped3d: 4, humanoid3d: 2 };

let mj: MainModule;
const live: MujocoRobotEnv[] = [];

const cfg = (robot: RobotId3D, terrain: Terrain3DId = 'flat'): RL3DConfig => ({
  ...DEFAULT_RL3D_CONFIG,
  robot,
  terrain,
});

const makeEnv = (robot: RobotId3D, terrain: Terrain3DId = 'flat'): MujocoRobotEnv => {
  const env = new MujocoRobotEnv(mj, cfg(robot, terrain));
  live.push(env);
  return env;
};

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

const zeros = (n: number): number[] => new Array<number>(n).fill(0);

function expectFiniteFrame(frame: SimFrame3D): void {
  const scalars = [frame.time, frame.step, frame.distance, frame.returnScore];
  const vectors = [
    ...scalars,
    ...frame.torsoPos,
    ...frame.torsoQuat,
    ...frame.torsoVel,
    ...frame.comPos,
    ...frame.geomPositions,
    ...frame.geomQuaternions,
    ...frame.footPositions.flat(),
    ...frame.actuatorTorques,
    ...frame.observations,
    ...frame.nnHidden1,
    ...frame.nnHidden2,
    ...frame.nnActions,
    ...frame.ballPositions.flat(),
    ...frame.contactForces.flatMap((c) => [...c.pos, ...c.force, c.magnitude, c.geom1, c.geom2]),
  ];
  const bad = vectors.filter((v) => !Number.isFinite(v));
  expect(bad).toEqual([]);
}

beforeAll(async () => {
  mj = await loadMujocoModule();
});

afterAll(() => {
  for (const env of live) env.dispose();
});

describe('loadMujocoModule', () => {
  it('returns the same cached MuJoCo 4.1.0 module', async () => {
    const again = await loadMujocoModule();
    expect(again).toBe(mj);
    expect(typeof mj.mj_step).toBe('function');
  });

  it('CONTROL_DT equals 4 x 0.004 s substeps', () => {
    expect(CONTROL_DT).toBeCloseTo(0.016, 12);
  });
});

describe.each(ROBOTS)('MujocoRobotEnv %s', (robot) => {
  const meta = ROBOT_META_3D[robot];

  describe.each(TERRAINS)('terrain %s', (terrain) => {
    it('compiles with exact obs/act dims, finite obs, valid geom specs and unit quaternions', () => {
      const xml = buildRobotMjcfXml(robot, terrain, 9.81);
      expect(xml).toContain('<option timestep="0.004" iterations="35" solver="Newton" gravity="0 0 -9.81"/>');
      expect(xml).toContain('name="floor"');

      const env = makeEnv(robot, terrain);
      expect(env.obsDim).toBe(meta.obsDim);
      expect(env.actDim).toBe(meta.actDim);
      expect(meta.obsDim).toBe(11 + 2 * meta.actDim);

      const obs = env.reset();
      expect(obs).toHaveLength(meta.obsDim);
      expect(obs.every(Number.isFinite)).toBe(true);
      // Starts slightly above nominal torso height, upright, with joints at rest.
      expect(Math.abs(obs[0])).toBeLessThan(0.06);
      expect(obs[1]).toBeCloseTo(1, 6);
      expect(obs.slice(11).every((v) => Math.abs(v) < 1e-9)).toBe(true);

      const specs = env.getGeomSpecs();
      expect(specs).toHaveLength(env.ngeom);
      specs.forEach((s, i) => {
        expect(s.geomIndex).toBe(i);
        expect(['plane', 'sphere', 'capsule', 'box', 'cylinder']).toContain(s.shape);
        expect(s.size.every(Number.isFinite)).toBe(true);
        expect(s.rgba.every((c) => c >= 0 && c <= 1)).toBe(true);
        if (s.actuatorIndex !== undefined) {
          expect(s.actuatorIndex).toBeGreaterThanOrEqual(0);
          expect(s.actuatorIndex).toBeLessThan(meta.actDim);
        }
      });
      const byRole = (role: string) => specs.filter((s) => s.role === role);
      expect(byRole('ground')).toHaveLength(1);
      expect(byRole('ground')[0].shape).toBe('plane');
      expect(byRole('torso').length).toBeGreaterThan(0);
      expect(byRole('torso').every((s) => s.bodyName === 'torso')).toBe(true);
      expect(byRole('sensor').length).toBeGreaterThan(0);
      expect(byRole('limb').length).toBeGreaterThan(0);
      expect(byRole('foot').map((s) => s.name)).toEqual(
        Array.from({ length: EXPECTED_FEET[robot] }, (_, i) => `foot_${i}`),
      );
      expect(byRole('ball').map((s) => s.name)).toEqual(['ball_0_geom', 'ball_1_geom', 'ball_2_geom', 'ball_3_geom']);
      expect(byRole('obstacle').length).toBe(TERRAIN_OBSTACLE_COUNT[terrain]);
      // Every actuator drives at least one visible limb/foot geom.
      const driven = new Set(specs.map((s) => s.actuatorIndex).filter((a) => a !== undefined));
      expect(driven.size).toBe(meta.actDim);

      const { frame, reward, done } = env.step(zeros(meta.actDim));
      expect(done).toBe(false);
      expect(Number.isFinite(reward)).toBe(true);
      expectFiniteFrame(frame);
      expect(frame.geomPositions).toBeInstanceOf(Float32Array);
      expect(frame.geomPositions).toHaveLength(env.ngeom * 3);
      expect(frame.geomQuaternions).toHaveLength(env.ngeom * 4);
      for (let g = 0; g < env.ngeom; g++) {
        const q = frame.geomQuaternions.subarray(g * 4, g * 4 + 4);
        expect(Math.hypot(q[0], q[1], q[2], q[3])).toBeCloseTo(1, 5);
      }
      expect(Math.hypot(...frame.torsoQuat)).toBeCloseTo(1, 6);
      expect(frame.observations).toHaveLength(meta.obsDim);
      expect(frame.footPositions).toHaveLength(EXPECTED_FEET[robot]);
      expect(frame.actuatorTorques).toHaveLength(meta.actDim);
      expect(frame.nnActions).toEqual(zeros(meta.actDim));
      expect(frame.ballPositions).toHaveLength(4);
      // Parked balls wait well below the floor.
      expect(frame.ballPositions.every((p) => p[2] < -5)).toBe(true);
    });
  });

  it('stands calmly under zero action for well over 0.4 s with feet loading the ground', () => {
    const env = makeEnv(robot);
    env.reset();
    let frame: SimFrame3D | null = null;
    const steps = Math.ceil(1.0 / CONTROL_DT);
    for (let s = 0; s < steps; s++) {
      const r = env.step(zeros(meta.actDim));
      expect(r.done).toBe(false);
      frame = r.frame;
    }
    expect(frame!.time).toBeCloseTo(steps * CONTROL_DT, 6);
    expect(frame!.torsoPos[2]).toBeGreaterThan(meta.nominalTorsoZ * 0.85);
    expect(Math.abs(frame!.torsoPos[1])).toBeLessThan(0.05);
    // Ground reaction roughly supports the robot's weight and points up.
    const fz = frame!.contactForces.reduce((sum, c) => sum + c.force[2], 0);
    expect(fz).toBeGreaterThan(0);
    expect(frame!.contactForces.length).toBeGreaterThanOrEqual(EXPECTED_FEET[robot]);
    // Parked balls never drift.
    expect(frame!.ballPositions.map((p) => p.map((v) => +v.toFixed(6)))).toEqual([
      [-5, -1.5, -8],
      [-5, -0.5, -8],
      [-5, 0.5, -8],
      [-5, 1.5, -8],
    ]);
  });

  it('survives a 400-step stress test with random, NaN and Infinity actions without non-finite output', () => {
    const env = makeEnv(robot, 'blocks');
    const rand = mulberry32(1234 + robot.length);
    env.reset();
    let resets = 0;
    for (let s = 0; s < 400; s++) {
      const actions = Array.from({ length: meta.actDim }, () => {
        const u = rand();
        if (u < 0.05) return Number.NaN;
        if (u < 0.08) return Number.POSITIVE_INFINITY;
        if (u < 0.11) return Number.NEGATIVE_INFINITY;
        return (rand() * 2 - 1) * 3;
      });
      if (s === 100) env.fireBall([-3, 0, 0.9], [0, 0, 0.5], 18);
      if (s === 150) env.setSpringTug([2, 2, 3], 1e6);
      if (s === 220) env.setSpringTug(null);
      const trace = { hidden1: [0.1, Number.NaN], hidden2: [Number.POSITIVE_INFINITY, -0.2] };
      const { frame, reward, done } = env.step(actions, trace);
      expect(Number.isFinite(reward)).toBe(true);
      expectFiniteFrame(frame);
      expect(frame.nnActions.every((a) => a >= -1 && a <= 1)).toBe(true);
      expect(frame.observations).toHaveLength(meta.obsDim);
      if (done) {
        const obs = env.reset();
        expect(obs.every(Number.isFinite)).toBe(true);
        resets++;
      }
    }
    expect(resets).toBeGreaterThanOrEqual(0);
    // Wrong-length / garbage action vectors are tolerated too.
    expectFiniteFrame(env.step([]).frame);
    expectFiniteFrame(env.step(new Array<number>(meta.actDim + 5).fill(Number.NaN)).frame);
  });

  it('fireBall aimed at the torso delivers a detectable impulse', () => {
    const hit = makeEnv(robot);
    const base = makeEnv(robot);
    hit.reset();
    base.reset();
    let torso: [number, number, number] = [0, 0, 0];
    for (let s = 0; s < 15; s++) {
      torso = hit.step(zeros(meta.actDim)).frame.torsoPos;
      base.step(zeros(meta.actDim));
    }
    hit.fireBall([torso[0], torso[1] + 3, torso[2]], torso, 13);
    let maxDv = 0;
    let ballNear = false;
    for (let s = 0; s < 30; s++) {
      const a = hit.step(zeros(meta.actDim)).frame;
      const b = base.step(zeros(meta.actDim)).frame;
      maxDv = Math.max(maxDv, Math.hypot(a.torsoVel[0] - b.torsoVel[0], a.torsoVel[1] - b.torsoVel[1]));
      const ball = a.ballPositions[0];
      if (Math.hypot(ball[0] - a.torsoPos[0], ball[1] - a.torsoPos[1]) < 0.6) ballNear = true;
    }
    expect(ballNear).toBe(true);
    expect(maxDv).toBeGreaterThan(0.25);
  });

  it('fires the 4 ball slots round-robin', () => {
    const env = makeEnv(robot);
    env.reset();
    for (let i = 0; i < 5; i++) env.fireBall([-6, i * 2 - 4, 3], [-6, i * 2 - 4, 6], 2);
    const { frame } = env.step(zeros(meta.actDim));
    // Slot 0 was re-fired by the 5th shot (y = 4); slots 1..3 hold shots 2..4.
    expect(frame.ballPositions.map((p) => Math.round(p[1]))).toEqual([4, -2, 0, 2]);
    expect(frame.ballPositions.every((p) => p[2] > 2)).toBe(true);
  });

  it('setSpringTug pulls the robot toward the target and releases cleanly', () => {
    const tug = makeEnv(robot);
    const base = makeEnv(robot);
    tug.reset();
    base.reset();
    const start = tug.step(zeros(meta.actDim)).frame.torsoPos;
    base.step(zeros(meta.actDim));
    const target: [number, number, number] = [start[0], start[1] + 2.5, start[2]];
    tug.setSpringTug(target);
    let a: SimFrame3D | null = null;
    let b: SimFrame3D | null = null;
    for (let s = 0; s < 40; s++) {
      a = tug.step(zeros(meta.actDim)).frame;
      b = base.step(zeros(meta.actDim)).frame;
    }
    expect(a!.torsoPos[1] - b!.torsoPos[1]).toBeGreaterThan(0.25);
    expect(Math.abs(target[1] - a!.torsoPos[1])).toBeLessThan(Math.abs(target[1] - start[1]));
    tug.setSpringTug(null);
    expectFiniteFrame(tug.step(zeros(meta.actDim)).frame);
  });

  it('reset is deterministic and dispose is idempotent', async () => {
    const env = await MujocoRobotEnv.create(cfg(robot));
    const first = env.reset();
    for (let s = 0; s < 20; s++) env.step(zeros(meta.actDim).map((_, i) => (i % 2 ? 0.5 : -0.5)));
    const again = env.reset();
    expect(again).toEqual(first);
    env.dispose();
    expect(() => env.dispose()).not.toThrow();
    expect(() => env.step(zeros(meta.actDim))).toThrow(/disposed/);
    expect(() => env.reset()).toThrow(/disposed/);
  });
});

describe('locomotion reward', () => {
  it('rewards forward progress over standing still', () => {
    const still = makeEnv('quadruped3d');
    const pushed = makeEnv('quadruped3d');
    still.reset();
    pushed.reset();
    for (let s = 0; s < 10; s++) {
      still.step(zeros(8));
      pushed.step(zeros(8));
    }
    const p = pushed.step(zeros(8)).frame.torsoPos;
    pushed.setSpringTug([p[0] + 3, p[1], p[2]], 200);
    let rStill = 0;
    let rPushed = 0;
    for (let s = 0; s < 30; s++) {
      rStill += still.step(zeros(8)).reward;
      rPushed += pushed.step(zeros(8)).reward;
    }
    expect(rPushed).toBeGreaterThan(rStill);
    expect(rStill).toBeGreaterThan(0);
  });

  it('flags a fall when the humanoid topples', () => {
    const env = makeEnv('humanoid3d');
    env.reset();
    env.setSpringTug([5, 0, 0], 2000);
    let done = false;
    for (let s = 0; s < 200 && !done; s++) done = env.step(zeros(10)).done;
    expect(done).toBe(true);
    const after = env.step(zeros(10));
    expect(after.done).toBe(true);
    expect(after.reward).toBe(0);
    expect(after.frame.alive).toBe(false);
  });
});
