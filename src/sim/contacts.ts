import type { DoubleBuffer, MainModule, MjData, MjModel } from '@mujoco/mujoco';
import type { ContactForce3D } from '../types/rl3d';
import { finiteOr } from './frameMath';

/** Contact force vectors kept per frame for the force overlay. */
const MAX_CONTACTS = 48;

/** Same torso-vs-ground/obstacle test as collectContacts(), reading only the geom ids (training fast path). */
export function torsoTouchesGround(data: MjData, isGroundGeom: Uint8Array, isTorsoGeom: Uint8Array): boolean {
  const ncon = data.ncon;
  if (ncon === 0) return false;
  const vec = data.contact;
  try {
    for (let c = 0; c < ncon; c++) {
      const con = vec.get(c);
      if (!con) continue;
      const g1 = con.geom1;
      const g2 = con.geom2;
      con.delete();
      if ((isGroundGeom[g1] && isTorsoGeom[g2]) || (isGroundGeom[g2] && isTorsoGeom[g1])) return true;
    }
  } finally {
    vec.delete();
  }
  return false;
}

/**
 * Robot / ball contacts against the ground or obstacles. Each contact's 6D force from mj_contactForce
 * (expressed in the contact frame) is rotated into world coordinates and signed so it is the force the
 * ground exerts on the robot. Every WASM handle obtained from `data.contact` is deleted.
 */
export function collectContacts(
mj: MainModule,
model: MjModel,
data: MjData,
contactBuf: DoubleBuffer,
isGroundGeom: Uint8Array,
isTorsoGeom: Uint8Array,
): { list: ContactForce3D[]; torsoHit: boolean } {
  const list: ContactForce3D[] = [];
  let torsoHit = false;
  const ncon = data.ncon;
  if (ncon === 0) return { list, torsoHit };
  const vec = data.contact;
  try {
    for (let c = 0; c < ncon; c++) {
      const con = vec.get(c);
      if (!con) continue;
      try {
        const g1 = con.geom1;
        const g2 = con.geom2;
        const ground1 = isGroundGeom[g1] === 1;
        const ground2 = isGroundGeom[g2] === 1;
        if (ground1 === ground2) continue;
        if ((ground1 && isTorsoGeom[g2]) || (ground2 && isTorsoGeom[g1])) torsoHit = true;
        if (list.length >= MAX_CONTACTS) continue;
        mj.mj_contactForce(model, data, c, contactBuf);
        const f = contactBuf.GetView() as Float64Array;
        const fr = con.frame as Float64Array;
        const p = con.pos as Float64Array;
        // Contact-frame force -> world: rows of `frame` are normal, tangent1, tangent2.
        // The force acts on geom2 along +normal; flip when the robot/ball is geom1.
        const sign = ground1 ? 1 : -1;
        const fx = sign * (f[0] * fr[0] + f[1] * fr[3] + f[2] * fr[6]);
        const fy = sign * (f[0] * fr[1] + f[1] * fr[4] + f[2] * fr[7]);
        const fz = sign * (f[0] * fr[2] + f[1] * fr[5] + f[2] * fr[8]);
        const force: [number, number, number] = [finiteOr(fx), finiteOr(fy), finiteOr(fz)];
        list.push({
          pos: [finiteOr(p[0]), finiteOr(p[1]), finiteOr(p[2])],
          force,
          magnitude: Math.hypot(force[0], force[1], force[2]),
          geom1: g1,
          geom2: g2,
        });
      } finally {
        con.delete();
      }
    }
  } finally {
    vec.delete();
  }
  return { list, torsoHit };
}
