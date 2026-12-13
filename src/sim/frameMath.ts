/** Small numeric helpers for turning raw MjData buffers into render frames. */

export const finiteOr = (v: number, fallback = 0): number => (Number.isFinite(v) ? v : fallback);

/** Row-major 3x3 rotation matrix at `o` -> unit quaternion [w, x, y, z] written into `out` at `oo`. */
export function mat2quat(m: ArrayLike<number>, o: number, out: Float32Array, oo: number): void {
  const r00 = m[o], r01 = m[o + 1], r02 = m[o + 2];
  const r10 = m[o + 3], r11 = m[o + 4], r12 = m[o + 5];
  const r20 = m[o + 6], r21 = m[o + 7], r22 = m[o + 8];
  const tr = r00 + r11 + r22;
  let w: number, x: number, y: number, z: number;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    w = 0.25 * s;
    x = (r21 - r12) / s;
    y = (r02 - r20) / s;
    z = (r10 - r01) / s;
  } else if (r00 > r11 && r00 > r22) {
    const s = Math.sqrt(1 + r00 - r11 - r22) * 2;
    w = (r21 - r12) / s;
    x = 0.25 * s;
    y = (r01 + r10) / s;
    z = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = Math.sqrt(1 + r11 - r00 - r22) * 2;
    w = (r02 - r20) / s;
    x = (r01 + r10) / s;
    y = 0.25 * s;
    z = (r12 + r21) / s;
  } else {
    const s = Math.sqrt(1 + r22 - r00 - r11) * 2;
    w = (r10 - r01) / s;
    x = (r02 + r20) / s;
    y = (r12 + r21) / s;
    z = 0.25 * s;
  }
  const n = Math.hypot(w, x, y, z);
  if (!(n > 1e-9) || !Number.isFinite(n)) {
    out[oo] = 1;
    out[oo + 1] = 0;
    out[oo + 2] = 0;
    out[oo + 3] = 0;
    return;
  }
  // Canonical hemisphere (w >= 0) keeps renderer slerps stable.
  const sgn = w < 0 ? -1 / n : 1 / n;
  out[oo] = w * sgn;
  out[oo + 1] = x * sgn;
  out[oo + 2] = y * sgn;
  out[oo + 3] = z * sgn;
}
