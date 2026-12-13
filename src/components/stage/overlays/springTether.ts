import * as THREE from 'three';
import type { Disposable } from '../constants';

/** Line + orb visualising the spring-tug tool: torso -> grabbed world point. */
export function createSpringTether(root: THREE.Group, disposables: Disposable[]) {
  const positions = new Float32Array(6);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const mat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.95 });
  const orbGeo = new THREE.SphereGeometry(0.085, 16, 12);
  const orbMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.9 });
  disposables.push(geo, mat, orbGeo, orbMat);
  const line = new THREE.Line(geo, mat);
  line.frustumCulled = false;
  line.visible = false;
  root.add(line);
  const orb = new THREE.Mesh(orbGeo, orbMat);
  orb.visible = false;
  root.add(orb);

  return {
    update(torso: THREE.Vector3, target: readonly [number, number, number] | null): void {
      if (!target) {
        line.visible = false;
        orb.visible = false;
        return;
      }
      positions[0] = torso.x;
      positions[1] = torso.y;
      positions[2] = torso.z;
      positions[3] = target[0];
      positions[4] = target[1];
      positions[5] = target[2];
      (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      line.visible = true;
      orb.position.set(target[0], target[1], target[2]);
      orb.visible = true;
    },
  };
}
