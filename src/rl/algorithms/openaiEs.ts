import type { PolicyGenome3D, RL3DConfig } from '../../types/rl3d';
import type { Rng } from '../prng';
import { centeredRanks, type EvaluateCandidate } from './common';

/** Adam step size is learningRate * this factor (rank-normalized gradients give ~unit-scale Adam steps). */
const ADAM_LR_SCALE = 0.1;
const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPS = 1e-8;
/** L2 weight decay coefficient folded into the gradient estimate. */
const ES_L2 = 0.005;

export interface AdamState {
  m: Float64Array;
  v: Float64Array;
  t: number;
}

/**
 * One iteration of OpenAI-ES (Salimans et al. 2017).
 *
 * Antithetic sampling of N = populationSize / 2 directions, centered-rank fitness shaping over all 2N
 * returns, gradient estimate g = 1/(2 N sigma) * sum_k (r+_k - r-_k) eps_k - l2 * theta, then an Adam
 * ascent step. `theta` is updated in place.
 */
export function openAiEsStep(
  theta: number[],
  config: RL3DConfig,
  rng: Rng,
  evaluate: EvaluateCandidate,
  adam: AdamState | null,
): { genomes: PolicyGenome3D[]; adam: AdamState } {
  const P = theta.length;
  const sigma = config.sigma;
  const N = Math.max(1, Math.floor(config.populationSize / 2));
  const eps: Float64Array[] = [];
  const plus: PolicyGenome3D[] = [];
  const minus: PolicyGenome3D[] = [];
  for (let k = 0; k < N; k++) {
    const e = new Float64Array(P);
    for (let i = 0; i < P; i++) e[i] = rng.gaussian();
    eps.push(e);
    const wp = new Array<number>(P);
    const wm = new Array<number>(P);
    for (let i = 0; i < P; i++) {
      wp[i] = theta[i] + sigma * e[i];
      wm[i] = theta[i] - sigma * e[i];
    }
    plus.push(evaluate(wp, `p${k}`));
    minus.push(evaluate(wm, `m${k}`));
  }

  const ranks = centeredRanks([...plus, ...minus].map((g) => g.returnScore));
  const grad = new Float64Array(P);
  for (let k = 0; k < N; k++) {
    const diff = ranks[k] - ranks[N + k];
    const e = eps[k];
    for (let i = 0; i < P; i++) grad[i] += diff * e[i];
  }
  const norm = 1 / (2 * N * sigma);
  for (let i = 0; i < P; i++) grad[i] = grad[i] * norm - ES_L2 * theta[i];

  const a: AdamState = adam && adam.m.length === P ? adam : { m: new Float64Array(P), v: new Float64Array(P), t: 0 };
  a.t += 1;
  const lr = config.learningRate * ADAM_LR_SCALE;
  const bc1 = 1 - Math.pow(ADAM_BETA1, a.t);
  const bc2 = 1 - Math.pow(ADAM_BETA2, a.t);
  for (let i = 0; i < P; i++) {
    a.m[i] = ADAM_BETA1 * a.m[i] + (1 - ADAM_BETA1) * grad[i];
    a.v[i] = ADAM_BETA2 * a.v[i] + (1 - ADAM_BETA2) * grad[i] * grad[i];
    const step = (lr * (a.m[i] / bc1)) / (Math.sqrt(a.v[i] / bc2) + ADAM_EPS);
    if (Number.isFinite(step)) theta[i] += step;
  }

  return { genomes: [...plus, ...minus], adam: a };
}
