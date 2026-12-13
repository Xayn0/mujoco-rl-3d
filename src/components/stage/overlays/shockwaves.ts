import * as THREE from 'three';
import { SHOCKWAVE_DURATION, SHOCKWAVE_POOL_SIZE, type Disposable } from '../constants';

interface ShockwaveSlot {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  active: boolean;
  age: number;
}

/** Pool of expanding floor rings marking ball impacts (round-robin reuse, no per-hit allocation). */
export function createShockwaves(root: THREE.Group, disposables: Disposable[]) {
  const geo = new THREE.RingGeometry(0.12, 0.2, 32);
  disposables.push(geo);
  const slots: ShockwaveSlot[] = [];
  let next = 0;
  for (let i = 0; i < SHOCKWAVE_POOL_SIZE; i++) {
    const material = new THREE.MeshBasicMaterial({
      color: 0xf97316,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    disposables.push(material);
    const mesh = new THREE.Mesh(geo, material);
    mesh.visible = false;
    root.add(mesh);
    slots.push({ mesh, material, active: false, age: 0 });
  }

  return {
    trigger(x: number, y: number): void {
      const slot = slots[next];
      next = (next + 1) % SHOCKWAVE_POOL_SIZE;
      slot.active = true;
      slot.age = 0;
      slot.mesh.position.set(x, y, 0.018);
      slot.mesh.scale.set(1, 1, 1);
      slot.material.opacity = 0.92;
      slot.mesh.visible = true;
    },
    update(dt: number): void {
      for (const s of slots) {
        if (!s.active) continue;
        s.age += dt;
        const p = s.age / SHOCKWAVE_DURATION;
        if (p >= 1) {
          s.active = false;
          s.mesh.visible = false;
        } else {
          const sc = 1 + p * 7.5;
          s.mesh.scale.set(sc, sc, 1);
          s.material.opacity = (1 - p) * (1 - p) * 0.9;
        }
      }
    },
  };
}

/** Fires a shockwave when a ball first comes within 0.55 m of the torso (edge-triggered per ball). */
export function createBallImpactDetector(maxBalls = 8) {
  const wasNear = new Uint8Array(maxBalls);
  return (
    balls: ReadonlyArray<readonly [number, number, number]>,
    torso: readonly [number, number, number],
    onImpact: (x: number, y: number) => void,
  ): void => {
    for (let b = 0; b < balls.length && b < maxBalls; b++) {
      const bp = balls[b];
      const near = bp[2] > -0.8 && Math.hypot(bp[0] - torso[0], bp[1] - torso[1], bp[2] - torso[2]) < 0.55;
      if (near && !wasNear[b]) onImpact(bp[0], bp[1]);
      wasNear[b] = near ? 1 : 0;
    }
  };
}
