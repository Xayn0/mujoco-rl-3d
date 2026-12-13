import * as THREE from 'three';
import type { SimFrame3D } from '../../../types/rl3d';
import { TRAIL_MAX_POINTS, type Disposable } from '../constants';

/** Ring buffer of the last TRAIL_MAX_POINTS centre-of-mass positions, drawn as one line. */
export function createComTrail(root: THREE.Group, disposables: Disposable[]) {
  const ringX = new Float32Array(TRAIL_MAX_POINTS);
  const ringY = new Float32Array(TRAIL_MAX_POINTS);
  const ringZ = new Float32Array(TRAIL_MAX_POINTS);
  let head = 0;
  let count = 0;
  let lastStep = -1;
  let lastX = 0;

  const positions = new Float32Array(TRAIL_MAX_POINTS * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setDrawRange(0, 0);
  const mat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.85 });
  disposables.push(geo, mat);
  const line = new THREE.Line(geo, mat);
  line.frustumCulled = false;
  root.add(line);

  return {
    reset(): void {
      head = 0;
      count = 0;
      lastStep = -1;
      geo.setDrawRange(0, 0);
    },
    /** Records one sample per physics step; clears itself on episode reset or a large CoM jump. */
    update(frame: SimFrame3D, show: boolean): void {
      if (frame.step <= 1 || Math.abs(frame.comPos[0] - lastX) > 1.8) {
        head = 0;
        count = 0;
        lastStep = -1;
      }
      if (frame.step !== lastStep) {
        lastStep = frame.step;
        lastX = frame.comPos[0];
        ringX[head] = frame.comPos[0];
        ringY[head] = frame.comPos[1];
        ringZ[head] = frame.comPos[2];
        head = (head + 1) % TRAIL_MAX_POINTS;
        if (count < TRAIL_MAX_POINTS) count++;
      }
      if (!show || count < 2) {
        line.visible = false;
        return;
      }
      const start = count === TRAIL_MAX_POINTS ? head : 0;
      for (let i = 0; i < count; i++) {
        const idx = (start + i) % TRAIL_MAX_POINTS;
        positions[i * 3] = ringX[idx];
        positions[i * 3 + 1] = ringY[idx];
        positions[i * 3 + 2] = ringZ[idx];
      }
      geo.setDrawRange(0, count);
      (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      line.visible = true;
    },
  };
}
