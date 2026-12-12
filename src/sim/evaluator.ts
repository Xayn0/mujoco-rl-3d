import { forwardPolicy } from '../rl/policy';
import type { RL3DEvalResult } from '../rl/trainers';
import type { PolicyGenome3D, RL3DConfig } from '../types/rl3d';
import { CONTROL_DT, type MujocoRobotEnv } from './mujocoEnv';

/**
 * Rolls out one deterministic episode of `genome` in `env` via the headless fast path.
 * `onObs` receives every RAW observation the policy acts on (for running normalization stats).
 */
export function evaluateGenomeHeadless(
  env: MujocoRobotEnv,
  genome: PolicyGenome3D,
  config: RL3DConfig,
  onObs?: (obs: number[]) => void,
): RL3DEvalResult {
  const maxSteps = Math.max(1, Math.round(config.episodeSeconds / CONTROL_DT));
  let obs = env.reset();
  let returnScore = 0;
  let distance = 0;
  let steps = 0;
  while (steps < maxSteps) {
    onObs?.(obs);
    const { actions } = forwardPolicy(genome.weights, genome.layerSizes, obs, genome.obsMean, genome.obsStd);
    const r = env.stepHeadless(actions);
    steps += 1;
    returnScore += r.reward;
    distance = r.distance;
    obs = r.obs;
    if (r.done) break;
  }
  const survivedSeconds = steps * CONTROL_DT;
  return {
    returnScore,
    distance,
    meanSpeed: survivedSeconds > 0 ? distance / survivedSeconds : 0,
    survivedSeconds,
    steps,
  };
}
