import { describe, expect, it } from 'vitest';
import { MAX_HULL_VERTS, computeConvexHull2D, isPointInsideConvexPolygon } from '../supportPolygon';

function hullOf(points: Array<[number, number]>) {
  const n = points.length;
  const xs = new Float32Array(16);
  const ys = new Float32Array(16);
  points.forEach(([x, y], i) => {
    xs[i] = x;
    ys[i] = y;
  });
  const hx = new Float32Array(MAX_HULL_VERTS);
  const hy = new Float32Array(MAX_HULL_VERTS);
  const count = computeConvexHull2D(xs, ys, n, new Int32Array(16), new Int32Array(16), new Int32Array(16), hx, hy);
  return { hx, hy, count };
}

describe('support polygon geometry', () => {
  it('drops interior feet and returns the counter-clockwise hull', () => {
    const { hx, hy, count } = hullOf([
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [0.5, 0.5],
    ]);
    expect(count).toBe(4);
    const pts = Array.from({ length: count }, (_, i) => [hx[i], hy[i]]);
    expect(pts).toEqual([
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ]);
  });

  it('classifies the centre-of-mass projection against the hull', () => {
    const { hx, hy, count } = hullOf([
      [0, 0],
      [1, 0],
      [0.5, 1],
    ]);
    expect(isPointInsideConvexPolygon(0.5, 0.3, hx, hy, count)).toBe(true);
    expect(isPointInsideConvexPolygon(1.5, 0.3, hx, hy, count)).toBe(false);
  });

  it('treats one or two grounded feet as a point / segment with a small tolerance', () => {
    const one = hullOf([[0, 0]]);
    expect(isPointInsideConvexPolygon(0.1, 0, one.hx, one.hy, one.count)).toBe(true);
    expect(isPointInsideConvexPolygon(0.3, 0, one.hx, one.hy, one.count)).toBe(false);
    const two = hullOf([
      [0, 0],
      [1, 0],
    ]);
    expect(isPointInsideConvexPolygon(0.5, 0.1, two.hx, two.hy, two.count)).toBe(true);
    expect(isPointInsideConvexPolygon(0.5, 0.5, two.hx, two.hy, two.count)).toBe(false);
    expect(isPointInsideConvexPolygon(0, 0, two.hx, two.hy, 0)).toBe(false);
  });
});
