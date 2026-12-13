import type { PolicyGenome3D, RL3DConfig } from '../../types/rl3d';
import type { Rng } from '../prng';
import { stdDev, type EvaluateCandidate } from './common';

/**
 * One iteration of Augmented Random Search V2-t (Mania, Guy & Recht 2018).
 *
 * Samples N = populationSize / 2 Gaussian directions, evaluates each antithetic pair theta +/- sigma*delta,
 * keeps the top b = round(eliteFraction * N) directions by max(R+, R-), and steps
 *   theta += lr / (b * sigma_R) * sum_k (R+_k - R-_k) * delta_k
 * where sigma_R is the std of the 2b elite returns. The "-t" (top directions) and reward-std scaling are
 * the V2-t variant; observation normalization ("V2") is shared by all algorithms in RL3DTrainer.
 * `theta` is updated in place. Returns all 2N evaluated genomes.
 */
export function arsStep(theta: number[], config: RL3DConfig, rng: Rng, evaluate: EvaluateCandidate): PolicyGenome3D[] {
  const P = theta.length;
  const sigma = config.sigma;
  const N = Math.max(1, Math.floor(config.populationSize / 2));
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
      wp[i] = theta[i] + sigma * d[i];
      wm[i] = theta[i] - sigma * d[i];
    }
    plus.push(evaluate(wp, `p${k}`));
    minus.push(evaluate(wm, `m${k}`));
  }

  const order = deltas.map((_, k) => k).sort((a, b) => {
    const sa = Math.max(plus[a].returnScore, minus[a].returnScore);
    const sb = Math.max(plus[b].returnScore, minus[b].returnScore);
    return sb - sa;
  });
  const b = Math.max(1, Math.min(N, Math.round(config.eliteFraction * N)));
  const elite = order.slice(0, b);
  const eliteRewards: number[] = [];
  for (const k of elite) eliteRewards.push(plus[k].returnScore, minus[k].returnScore);
  const sigmaR = Math.max(stdDev(eliteRewards), 1e-6);

  const scale = config.learningRate / (b * sigmaR);
  const update = new Float64Array(P);
  for (const k of elite) {
    const diff = plus[k].returnScore - minus[k].returnScore;
    const d = deltas[k];
    for (let i = 0; i < P; i++) update[i] += diff * d[i];
  }
  for (let i = 0; i < P; i++) {
    const next = theta[i] + scale * update[i];
    if (Number.isFinite(next)) theta[i] = next;
  }

  return [...plus, ...minus];
}
