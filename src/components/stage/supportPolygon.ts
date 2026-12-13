/**
 * Allocation-free 2D geometry for the support-polygon overlay: monotone-chain convex hull of the
 * grounded feet and a point-in-polygon test for the centre-of-mass projection.
 */

export const MAX_HULL_VERTS = 16;

export function cross2(ox: number, oy: number, ax: number, ay: number, bx: number, by: number): number {
  return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
}

/**
 * In-place 2D convex hull (Monotone Chain) writing up to MAX_HULL_VERTS points into outX / outY.
 * Zero per-frame heap allocations.
 */
export function computeConvexHull2D(
  ptsX: Float32Array,
  ptsY: Float32Array,
  count: number,
  idxScratch: Int32Array,
  lowerScratch: Int32Array,
  upperScratch: Int32Array,
  outX: Float32Array,
  outY: Float32Array,
): number {
  if (count <= 0) return 0;
  for (let i = 0; i < count; i++) idxScratch[i] = i;
  // Insertion sort (count <= 8 feet)
  for (let i = 1; i < count; i++) {
    const key = idxScratch[i];
    const kx = ptsX[key];
    const ky = ptsY[key];
    let j = i - 1;
    while (j >= 0) {
      const pj = idxScratch[j];
      if (ptsX[pj] > kx || (ptsX[pj] === kx && ptsY[pj] > ky)) {
        idxScratch[j + 1] = pj;
        j--;
      } else {
        break;
      }
    }
    idxScratch[j + 1] = key;
  }

  if (count <= 2) {
    for (let i = 0; i < count; i++) {
      outX[i] = ptsX[idxScratch[i]];
      outY[i] = ptsY[idxScratch[i]];
    }
    return count;
  }

  let lLen = 0;
  for (let i = 0; i < count; i++) {
    const p = idxScratch[i];
    while (lLen >= 2) {
      const a = lowerScratch[lLen - 2];
      const b = lowerScratch[lLen - 1];
      if (cross2(ptsX[a], ptsY[a], ptsX[b], ptsY[b], ptsX[p], ptsY[p]) <= 0) lLen--;
      else break;
    }
    lowerScratch[lLen++] = p;
  }

  let uLen = 0;
  for (let i = count - 1; i >= 0; i--) {
    const p = idxScratch[i];
    while (uLen >= 2) {
      const a = upperScratch[uLen - 2];
      const b = upperScratch[uLen - 1];
      if (cross2(ptsX[a], ptsY[a], ptsX[b], ptsY[b], ptsX[p], ptsY[p]) <= 0) uLen--;
      else break;
    }
    upperScratch[uLen++] = p;
  }

  let outLen = 0;
  for (let i = 0; i < lLen - 1 && outLen < MAX_HULL_VERTS; i++) {
    const p = lowerScratch[i];
    outX[outLen] = ptsX[p];
    outY[outLen] = ptsY[p];
    outLen++;
  }
  for (let i = 0; i < uLen - 1 && outLen < MAX_HULL_VERTS; i++) {
    const p = upperScratch[i];
    outX[outLen] = ptsX[p];
    outY[outLen] = ptsY[p];
    outLen++;
  }
  return outLen;
}

export function isPointInsideConvexPolygon(
  px: number,
  py: number,
  hullX: Float32Array,
  hullY: Float32Array,
  n: number,
): boolean {
  if (n === 0) return false;
  if (n === 1) return Math.hypot(px - hullX[0], py - hullY[0]) < 0.16;
  if (n === 2) {
    const dx = hullX[1] - hullX[0];
    const dy = hullY[1] - hullY[0];
    const len2 = dx * dx + dy * dy;
    const t = len2 > 1e-6 ? Math.max(0, Math.min(1, ((px - hullX[0]) * dx + (py - hullY[0]) * dy) / len2)) : 0;
    return Math.hypot(px - (hullX[0] + t * dx), py - (hullY[0] + t * dy)) < 0.16;
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    if (cross2(hullX[i], hullY[i], hullX[j], hullY[j], px, py) < -0.02) {
      return false;
    }
  }
  return true;
}
