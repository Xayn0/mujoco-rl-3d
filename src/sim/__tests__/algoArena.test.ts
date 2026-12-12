// @vitest-environment node
// Real MuJoCo 4.1.0 checks for the v2.0 showcase modes: the baked 3-algorithm arena champions,
// the Evolution Story chapter builder, live leaderboard ranking, and the ramps / slalom terrains.
import { statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import type { MainModule } from '@mujoco/mujoco';
import { ALGO_ARENA_LANES, ARENA_MAIN_ALGORITHM, rankArenaLanes } from '../../rl/algoArena';
import { ALGO_PRESETS_3D } from '../../rl/algoPresets';
import { buildEvolutionStory, evolutionStoryDuration } from '../../rl/evolutionStory';
import { forwardPolicy } from '../../rl/policy';
import { TRAINED_PRESETS_3D } from '../../rl/presets';
import { sanitizeRL3DConfigPatch } from '../../rl/serialization';
import {
  DEFAULT_RL3D_CONFIG,
  ROBOT_META_3D,
  type Algorithm3DId,
  type RL3DConfig,
  type RobotId3D,
} from '../../types/rl3d';
import { evaluateGenomeHeadless } from '../evaluator';
import { SLALOM_PILLARS, buildRobotMjcfXml } from '../mjcfModels';
import { loadMujocoModule } from '../mujocoLoader';
import { CONTROL_DT, MujocoRobotEnv } from '../mujocoEnv';

const ROBOTS: RobotId3D[] = ['ant3d', 'quadruped3d', 'humanoid3d'];
const ALGOS: Algorithm3DId[] = ['ars', 'sep-cma-es', 'openai-es'];
/** Mirrors TARGETS in scripts/bake-algo-presets.ts. */
const ARS_MIN_DISTANCE: Record<RobotId3D, number> = { quadruped3d: 8, ant3d: 8, humanoid3d: 3 };
const OPENAI_ES_MIN_DISTANCE: Record<RobotId3D, number> = { quadruped3d: 3, ant3d: 3, humanoid3d: 1.5 };

let mj: MainModule;
const live: MujocoRobotEnv[] = [];
const flatConfig = (robot: RobotId3D, algorithm: Algorithm3DId = 'ars'): RL3DConfig => ({
  ...DEFAULT_RL3D_CONFIG,
  robot,
  algorithm,
  terrain: 'flat',
  gravity: 9.81,
  episodeSeconds: 8,
});
const makeEnv = (config: RL3DConfig): MujocoRobotEnv => {
  const env = new MujocoRobotEnv(mj, config);
  live.push(env);
  return env;
};

beforeAll(async () => {
  mj = await loadMujocoModule();
});

afterAll(() => {
  for (const env of live) env.dispose();
});

describe('ALGO_PRESETS_3D (baked 3-algorithm arena champions)', () => {
  it('stays compact (< 150 KB) and reuses the Sep-CMA-ES studio champion verbatim', () => {
    const path = fileURLToPath(new URL('../../rl/algoPresets.ts', import.meta.url));
    expect(statSync(path).size).toBeLessThan(150 * 1024);
    for (const robot of ROBOTS) {
      expect(ALGO_PRESETS_3D[robot]['sep-cma-es']).toBe(TRAINED_PRESETS_3D[robot].champion);
    }
  });

  it.each(ROBOTS)('%s: every algorithm has a policy with the exact robot layer sizes and 4-decimal weights', (robot) => {
    const meta = ROBOT_META_3D[robot];
    for (const algo of ALGOS) {
      const g = ALGO_PRESETS_3D[robot][algo];
      expect(g.layerSizes[0]).toBe(meta.obsDim);
      expect(g.layerSizes[g.layerSizes.length - 1]).toBe(meta.actDim);
      expect(g.weights.every(Number.isFinite)).toBe(true);
      expect(g.weights.every((w) => Math.abs(w * 1e4 - Math.round(w * 1e4)) < 1e-6)).toBe(true);
    }
    const ids = new Set(ALGOS.map((a) => ALGO_PRESETS_3D[robot][a].id));
    expect(ids.size).toBe(3);
  });

  it.each(ROBOTS)('%s: baked ARS and OpenAI ES champions reproduce their distances in real MuJoCo', (robot) => {
    for (const algo of ['ars', 'openai-es'] as const) {
      const g = ALGO_PRESETS_3D[robot][algo];
      const env = makeEnv(flatConfig(robot, algo));
      const res = evaluateGenomeHeadless(env, g, flatConfig(robot, algo));
      expect(res.distance).toBeCloseTo(g.distance, 2);
      expect(res.survivedSeconds).toBeGreaterThanOrEqual(7.5);
      const min = algo === 'ars' ? ARS_MIN_DISTANCE[robot] : OPENAI_ES_MIN_DISTANCE[robot];
      expect(res.distance).toBeGreaterThanOrEqual(min);
    }
  });

  it.each(ROBOTS)('%s: OpenAI ES drives a gait distinct from ARS and Sep-CMA-ES', (robot) => {
    // Same start state -> compare the first 60 control steps of joint commands.
    const trace = (algo: Algorithm3DId): number[] => {
      const env = makeEnv(flatConfig(robot, algo));
      const g = ALGO_PRESETS_3D[robot][algo];
      let obs = env.reset();
      const out: number[] = [];
      for (let s = 0; s < 60; s++) {
        const { actions } = forwardPolicy(g.weights, g.layerSizes, obs, g.obsMean, g.obsStd);
        out.push(...actions);
        obs = env.stepHeadless(actions).obs;
      }
      return out;
    };
    const oes = trace('openai-es');
    for (const other of ['ars', 'sep-cma-es'] as const) {
      const o = trace(other);
      const meanAbsDiff = o.reduce((s, v, i) => s + Math.abs(v - oes[i]), 0) / o.length;
      expect(meanAbsDiff).toBeGreaterThan(0.05);
    }
  });
});

describe('rankArenaLanes', () => {
  it('orders lanes by live distance with stable ties and medal ranks', () => {
    const standings = rankArenaLanes([
      { algorithm: 'ars', distance: 3.2 },
      { algorithm: 'sep-cma-es', distance: 7.5 },
      { algorithm: 'openai-es', distance: Number.NaN },
    ]);
    expect(standings.map((s) => [s.algorithm, s.rank])).toEqual([
      ['sep-cma-es', 1],
      ['ars', 2],
      ['openai-es', 3],
    ]);
    expect(standings[2].distance).toBe(0);
    expect(standings[0].label).toBe('Sep-CMA-ES');

    const tie = rankArenaLanes([
      { algorithm: 'ars', distance: 1 },
      { algorithm: 'openai-es', distance: 1 },
    ]);
    expect(tie.map((s) => s.algorithm)).toEqual(['ars', 'openai-es']);
  });

  it('lays out Cyan ARS / Emerald Sep-CMA-ES / Amber OpenAI ES lanes at y = +1.55 / 0 / -1.55', () => {
    expect(ALGO_ARENA_LANES.map((l) => [l.algorithm, l.laneY])).toEqual([
      ['ars', 1.55],
      ['sep-cma-es', 0],
      ['openai-es', -1.55],
    ]);
    expect(ARENA_MAIN_ALGORITHM).toBe('sep-cma-es');
  });
});

describe('buildEvolutionStory', () => {
  it.each(ROBOTS)('%s: 4 real chapters Gen 1 -> early -> balance -> champion', (robot) => {
    const preset = TRAINED_PRESETS_3D[robot];
    const stages = buildEvolutionStory(preset);
    expect(stages.map((s) => s.key)).toEqual(['untrained', 'early', 'balance', 'champion']);
    expect(stages.map((s) => s.durationSec)).toEqual([3.2, 3.5, 4.0, 6.0]);
    expect(evolutionStoryDuration(stages)).toBeCloseTo(16.7, 6);
    expect(stages[0].genome).toBe(preset.baseline);
    expect(stages[0].generation).toBe(1);
    expect(stages[3].genome).toBe(preset.champion);
    // Generations strictly increase and every chapter replays a real baked milestone genome.
    for (let i = 1; i < stages.length; i++) expect(stages[i].generation).toBeGreaterThan(stages[i - 1].generation);
    const milestoneGenomes = new Set(preset.milestones.map((m) => m.genome));
    for (const s of stages) expect(milestoneGenomes.has(s.genome) || s.genome === preset.baseline).toBe(true);
    expect(stages[2].generation).toBeGreaterThanOrEqual(25);
    expect(stages[2].generation).toBeLessThanOrEqual(50);
  });

  it('labels the quadruped reel GEN 1 · 0.37m ... GEN 150 · 20.38m', () => {
    const stages = buildEvolutionStory(TRAINED_PRESETS_3D.quadruped3d);
    expect(stages[0].headline).toBe(`GEN 1 · ${TRAINED_PRESETS_3D.quadruped3d.baseline.distance.toFixed(2)}m`);
    expect(stages[3].headline).toBe('GEN 150 · 20.38m');
    expect(stages[1].headline).toMatch(/^GEN 10 · /);
  });
});

describe('ramps & slalom terrains', () => {
  it('accepts the new terrains through sanitizeRL3DConfigPatch', () => {
    expect(sanitizeRL3DConfigPatch({ terrain: 'ramps' }).terrain).toBe('ramps');
    expect(sanitizeRL3DConfigPatch({ terrain: 'slalom' }).terrain).toBe('slalom');
    expect(sanitizeRL3DConfigPatch({ terrain: 'lava' }).terrain).toBeUndefined();
  });

  it('builds ramps whose top surfaces start and end flush with the floor', () => {
    const env = makeEnv({ ...flatConfig('quadruped3d'), terrain: 'ramps' });
    const xml = buildRobotMjcfXml('quadruped3d', 'ramps', 9.81);
    expect(xml).toContain('ramp_up_0');
    expect(xml).toContain('ramp_down_2');
    const ramps = env.getGeomSpecs().filter((s) => s.name.startsWith('ramp_'));
    expect(ramps).toHaveLength(9);
    const frame = env.getCurrentFrame();
    // Highest point of every hump is a gentle, walkable rise.
    const tops = ramps.filter((s) => s.name.startsWith('ramp_top_'));
    for (const top of tops) {
      const z = frame.geomPositions[top.geomIndex * 3 + 2] + top.size[2];
      expect(z).toBeGreaterThan(0.05);
      expect(z).toBeLessThan(0.15);
    }
  });

  it('places slalom pillars clear of the straight runway', () => {
    const env = makeEnv({ ...flatConfig('ant3d'), terrain: 'slalom' });
    const pillars = env.getGeomSpecs().filter((s) => s.name.startsWith('pillar_'));
    expect(pillars).toHaveLength(SLALOM_PILLARS);
    const frame = env.getCurrentFrame();
    const sides = new Set<number>();
    for (const p of pillars) {
      const y = frame.geomPositions[p.geomIndex * 3 + 1];
      expect(Math.abs(y) - p.size[0]).toBeGreaterThan(0.6);
      sides.add(Math.sign(y));
    }
    expect(sides.size).toBe(2);
  });

  it.each(['ramps', 'slalom'] as const)('quadruped champion keeps walking forward on %s', (terrain) => {
    const config: RL3DConfig = { ...flatConfig('quadruped3d', 'sep-cma-es'), terrain };
    const env = makeEnv(config);
    const res = evaluateGenomeHeadless(env, TRAINED_PRESETS_3D.quadruped3d.champion, config);
    expect(Number.isFinite(res.distance)).toBe(true);
    expect(res.distance).toBeGreaterThan(1);
    expect(res.steps * CONTROL_DT).toBeGreaterThan(1);
  });
});
