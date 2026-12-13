import type { PolicyGenome3D } from '../../types/rl3d';

/**
 * Evaluates one candidate weight vector (one full MuJoCo episode) and returns the scored genome.
 * `tag` only labels the genome id (e.g. `p3` = third positive antithetic sample).
 */
export type EvaluateCandidate = (weights: number[], tag: string) => PolicyGenome3D;

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let s = 0;
  for (const v of values) s += v;
  return s / values.length;
}

/** Population standard deviation. */
export function stdDev(values: number[]): number {
  if (values.length === 0) return 0;
  const m = mean(values);
  let s = 0;
  for (const v of values) s += (v - m) * (v - m);
  return Math.sqrt(s / values.length);
}

/** Centered ranks in [-0.5, 0.5] with averaged ranks for ties. */
export function centeredRanks(values: number[]): number[] {
  const n = values.length;
  if (n <= 1) return values.map(() => 0);
  const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
  const ranks = new Array<number>(n).fill(0);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && values[order[j + 1]] === values[order[i]]) j++;
    const avg = (i + j) / 2;
    for (let k = i; k <= j; k++) ranks[order[k]] = avg / (n - 1) - 0.5;
    i = j + 1;
  }
  return ranks;
}
