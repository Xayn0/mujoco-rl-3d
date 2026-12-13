import { describe, expect, it } from 'vitest';
import { centeredRanks, mean, stdDev } from '../algorithms/common';

describe('ES fitness-shaping helpers', () => {
  it('maps returns to centered ranks in [-0.5, 0.5], independent of scale', () => {
    expect(centeredRanks([10, -3, 1e6])).toEqual([0, -0.5, 0.5]);
    expect(centeredRanks([0.1, 0.2, 0.3, 0.4])).toEqual(centeredRanks([1, 20, 300, 4000]));
  });

  it('averages ranks of tied returns', () => {
    expect(centeredRanks([5, 5, 1])).toEqual([0.25, 0.25, -0.5]);
    expect(centeredRanks([7])).toEqual([0]);
  });

  it('computes population mean and standard deviation', () => {
    expect(mean([])).toBe(0);
    expect(mean([1, 2, 3])).toBe(2);
    expect(stdDev([2, 4, 4, 4, 5, 5, 7, 9])).toBe(2);
  });
});
