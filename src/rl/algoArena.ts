import type { Algorithm3DId, SimFrame3D } from '../types/rl3d';

/**
 * Static lane layout for the live 3-Algorithm Arena. `laneY` is the MuJoCo world-y offset each
 * robot is rendered at (every lane simulates in its own MujocoRobotEnv centred on y = 0).
 */
export interface ArenaLaneSpec {
  algorithm: Algorithm3DId;
  label: string;
  laneY: number;
  color: string;
}

export const ALGO_ARENA_LANES: readonly ArenaLaneSpec[] = [
  { algorithm: 'ars', label: 'ARS V2-t', laneY: 1.55, color: '#22d3ee' },
  { algorithm: 'sep-cma-es', label: 'Sep-CMA-ES', laneY: 0, color: '#10b981' },
  { algorithm: 'openai-es', label: 'OpenAI ES', laneY: -1.55, color: '#f59e0b' },
];

/** The Sep-CMA-ES lane is driven by the main studio env; the other two get their own envs. */
export const ARENA_MAIN_ALGORITHM: Algorithm3DId = 'sep-cma-es';

/** Live render view of one extra arena lane (interpolated by the 3D stage between prev and curr). */
export interface ArenaLaneView extends ArenaLaneSpec {
  frame: SimFrame3D | null;
  prevFrame: SimFrame3D | null;
}

export interface ArenaStanding {
  algorithm: Algorithm3DId;
  label: string;
  color: string;
  distance: number;
  rank: number;
}

/** Sorts lanes by live distance (descending); ties keep lane order. Non-finite distances count as 0. */
export function rankArenaLanes(
  entries: ReadonlyArray<{ algorithm: Algorithm3DId; distance: number }>,
): ArenaStanding[] {
  return entries
    .map((e, order) => {
      const lane = ALGO_ARENA_LANES.find((l) => l.algorithm === e.algorithm);
      return {
        algorithm: e.algorithm,
        label: lane?.label ?? e.algorithm,
        color: lane?.color ?? '#ffffff',
        distance: Number.isFinite(e.distance) ? e.distance : 0,
        order,
      };
    })
    .sort((a, b) => b.distance - a.distance || a.order - b.order)
    .map(({ order: _order, ...rest }, i) => ({ ...rest, rank: i + 1 }));
}
