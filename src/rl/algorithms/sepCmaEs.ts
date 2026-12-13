import type { PolicyGenome3D, RL3DConfig } from '../../types/rl3d';
import type { Rng } from '../prng';
import type { EvaluateCandidate } from './common';

export const SIGMA_MIN = 0.01;
export const SIGMA_MAX = 0.8;

/** Persistent Sep-CMA-ES state: global step size, diagonal covariance and the two evolution paths. */
export interface CmaState {
  sigmaG: number;
  c: Float64Array;
  ps: Float64Array;
  pc: Float64Array;
  t: number;
}

/**
 * One generation of separable CMA-ES (Ros & Hansen 2008).
 *
 * Diagonal covariance C = diag(c) keeps each update O(n) for the ~700-parameter policies. Uses lambda =
 * populationSize samples, mu = lambda/2 log-weighted parents, cumulative step-size adaptation (CSA) on
 * sigma_g, and rank-one + rank-mu updates of c with learning rates scaled by (n + 2) / 3 as proposed for
 * the separable variant. Every effective per-coordinate std sigma_g * sqrt(c_i) is clamped to
 * [SIGMA_MIN, SIGMA_MAX]. `theta` (the mean) is updated in place.
 */
export function sepCmaStep(
  theta: number[],
  config: RL3DConfig,
  rng: Rng,
  evaluate: EvaluateCandidate,
  state: CmaState | null,
): { genomes: PolicyGenome3D[]; state: CmaState } {
  const n = theta.length;
  const lambda = Math.max(4, config.populationSize);
  const mu = Math.max(1, Math.floor(lambda / 2));
  const rawW: number[] = [];
  for (let i = 0; i < mu; i++) rawW.push(Math.log(mu + 0.5) - Math.log(i + 1));
  const wSum = rawW.reduce((s, v) => s + v, 0);
  const w = rawW.map((v) => v / wSum);
  const muEff = 1 / w.reduce((s, v) => s + v * v, 0);

  const cs = (muEff + 2) / (n + muEff + 5);
  const ds = 1 + 2 * Math.max(0, Math.sqrt((muEff - 1) / (n + 1)) - 1) + cs;
  const cc = (4 + muEff / n) / (n + 4 + (2 * muEff) / n);
  const sepScale = (n + 2) / 3;
  const c1Full = 2 / ((n + 1.3) * (n + 1.3) + muEff);
  const cmuFull = Math.min(1 - c1Full, (2 * (muEff - 2 + 1 / muEff)) / ((n + 2) * (n + 2) + muEff));
  let c1 = c1Full * sepScale;
  let cmu = cmuFull * sepScale;
  if (c1 + cmu > 0.9) {
    const f = 0.9 / (c1 + cmu);
    c1 *= f;
    cmu *= f;
  }
  const chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));

  const st: CmaState = state ?? {
    sigmaG: Math.min(SIGMA_MAX, Math.max(SIGMA_MIN, config.sigma)),
    c: new Float64Array(n).fill(1),
    ps: new Float64Array(n),
    pc: new Float64Array(n),
    t: 0,
  };

  const zs: Float64Array[] = [];
  const ys: Float64Array[] = [];
  const genomes: PolicyGenome3D[] = [];
  for (let k = 0; k < lambda; k++) {
    const z = new Float64Array(n);
    const y = new Float64Array(n);
    const x = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      z[i] = rng.gaussian();
      y[i] = Math.sqrt(st.c[i]) * z[i];
      x[i] = theta[i] + st.sigmaG * y[i];
    }
    zs.push(z);
    ys.push(y);
    genomes.push(evaluate(x, `s${k}`));
  }

  const order = genomes.map((_, k) => k).sort((a, b) => genomes[b].returnScore - genomes[a].returnScore);
  const yw = new Float64Array(n);
  const zw = new Float64Array(n);
  const y2w = new Float64Array(n);
  for (let r = 0; r < mu; r++) {
    const k = order[r];
    for (let i = 0; i < n; i++) {
      yw[i] += w[r] * ys[k][i];
      zw[i] += w[r] * zs[k][i];
      y2w[i] += w[r] * ys[k][i] * ys[k][i];
    }
  }

  st.t += 1;
  let psNorm2 = 0;
  const psGain = Math.sqrt(cs * (2 - cs) * muEff);
  for (let i = 0; i < n; i++) {
    st.ps[i] = (1 - cs) * st.ps[i] + psGain * zw[i];
    psNorm2 += st.ps[i] * st.ps[i];
  }
  const psNorm = Math.sqrt(psNorm2);
  const hsig = psNorm / Math.sqrt(1 - Math.pow(1 - cs, 2 * st.t)) / chiN < 1.4 + 2 / (n + 1) ? 1 : 0;
  const pcGain = hsig * Math.sqrt(cc * (2 - cc) * muEff);

  for (let i = 0; i < n; i++) {
    const next = theta[i] + st.sigmaG * yw[i];
    if (Number.isFinite(next)) theta[i] = next;
    st.pc[i] = (1 - cc) * st.pc[i] + pcGain * yw[i];
    st.c[i] = (1 - c1 - cmu) * st.c[i] + c1 * (st.pc[i] * st.pc[i] + (1 - hsig) * cc * (2 - cc) * st.c[i]) + cmu * y2w[i];
  }
  st.sigmaG *= Math.exp((cs / ds) * (psNorm / chiN - 1));

  // Keep every effective per-coordinate std sigmaG * sqrt(C_i) inside [SIGMA_MIN, SIGMA_MAX].
  st.sigmaG = Math.min(SIGMA_MAX, Math.max(SIGMA_MIN, Number.isFinite(st.sigmaG) ? st.sigmaG : config.sigma));
  const cLo = (SIGMA_MIN / st.sigmaG) ** 2;
  const cHi = (SIGMA_MAX / st.sigmaG) ** 2;
  for (let i = 0; i < n; i++) {
    const ci = Number.isFinite(st.c[i]) ? st.c[i] : 1;
    st.c[i] = Math.min(cHi, Math.max(cLo, ci));
  }

  return { genomes, state: st };
}

/** Mean effective per-coordinate step size sigma_g * sqrt(c_i), reported as the iteration's sigma. */
export function meanEffectiveSigma(state: CmaState): number {
  let s = 0;
  for (let i = 0; i < state.c.length; i++) s += state.sigmaG * Math.sqrt(state.c[i]);
  return s / state.c.length;
}
