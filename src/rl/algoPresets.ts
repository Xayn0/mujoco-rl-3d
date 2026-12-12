/**
 * Baked real-MuJoCo champions for the 3-algorithm arena.
 *
 * ARS V2-t and OpenAI-ES genomes live in `data/arena-presets.json` (written by
 * `scripts/bake-algo-presets.ts`); the Sep-CMA-ES lane reuses `TRAINED_PRESETS_3D[robot].champion`.
 */
import type { Algorithm3DId, PolicyGenome3D, RobotId3D } from '../types/rl3d';
import arenaPresetsJson from './data/arena-presets.json';
import { decodeArenaPresets } from './presetFormat';
import { TRAINED_PRESETS_3D } from './presets';

const baked = decodeArenaPresets(arenaPresetsJson);

const lanesFor = (robot: RobotId3D): Record<Algorithm3DId, PolicyGenome3D> => ({
  ars: baked[robot].ars,
  'sep-cma-es': TRAINED_PRESETS_3D[robot].champion,
  'openai-es': baked[robot]['openai-es'],
});

export const ALGO_PRESETS_3D: Record<RobotId3D, Record<Algorithm3DId, PolicyGenome3D>> = {
  ant3d: lanesFor('ant3d'),
  quadruped3d: lanesFor('quadruped3d'),
  humanoid3d: lanesFor('humanoid3d'),
};
