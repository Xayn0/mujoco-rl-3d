import * as THREE from 'three';
import type { ContactForce3D } from '../../../types/rl3d';
import { FORCE_POOL_SIZE, type Disposable } from '../constants';

/**
 * Pooled ground-reaction-force arrows (one per MuJoCo contact, up to FORCE_POOL_SIZE). The arrow
 * length scales with |F| and is clamped so very stiff contacts stay readable.
 */
export function createForceArrows(root: THREE.Group, disposables: Disposable[]) {
  const arrows: THREE.ArrowHelper[] = [];
  const defaultDir = new THREE.Vector3(0, 0, 1);
  const defaultOrigin = new THREE.Vector3(0, 0, 0);
  for (let i = 0; i < FORCE_POOL_SIZE; i++) {
    const arrow = new THREE.ArrowHelper(defaultDir, defaultOrigin, 0.5, 0x34d399, 0.14, 0.08);
    arrow.visible = false;
    root.add(arrow);
    arrows.push(arrow);
    disposables.push(arrow);
  }
  const dir = new THREE.Vector3();

  return {
    update(contacts: ContactForce3D[], show: boolean): void {
      for (let i = 0; i < FORCE_POOL_SIZE; i++) {
        const arrow = arrows[i];
        if (!show || i >= contacts.length || contacts[i].magnitude <= 0.5) {
          arrow.visible = false;
          continue;
        }
        const c = contacts[i];
        dir.set(c.force[0], c.force[1], c.force[2]);
        const mag = dir.length();
        if (mag <= 1e-4) {
          arrow.visible = false;
          continue;
        }
        dir.divideScalar(mag);
        arrow.position.set(c.pos[0], c.pos[1], c.pos[2]);
        arrow.setDirection(dir);
        const len = Math.min(1.35, Math.max(0.16, mag * 0.0085));
        arrow.setLength(len, Math.min(0.22, len * 0.28), Math.min(0.11, len * 0.16));
        arrow.visible = true;
      }
    },
  };
}
