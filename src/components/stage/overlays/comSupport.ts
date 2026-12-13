import * as THREE from 'three';
import type { SimFrame3D } from '../../../types/rl3d';
import { SUPPORT_SAFE_COLOR, SUPPORT_WARN_COLOR, lerp, type Disposable } from '../constants';
import { MAX_HULL_VERTS, computeConvexHull2D, isPointInsideConvexPolygon } from '../supportPolygon';

const FOOT_CONTACT_Z = 0.14;
const MAX_FEET = 16;

function writeFloorVertex(buf: Float32Array, offset: number, x: number, y: number, z: number): number {
  buf[offset] = x;
  buf[offset + 1] = y;
  buf[offset + 2] = z;
  return offset + 3;
}

/**
 * Centre-of-mass plumb line, floor reticle and the support polygon (convex hull of grounded feet).
 * The polygon turns amber when the CoM projection leaves it, i.e. the pose is statically unstable.
 * All buffers are preallocated; update() performs no heap allocation.
 */
export function createComSupportOverlay(root: THREE.Group, disposables: Disposable[]) {
  const plumbPositions = new Float32Array(6);
  const plumbGeo = new THREE.BufferGeometry();
  plumbGeo.setAttribute('position', new THREE.BufferAttribute(plumbPositions, 3));
  const plumbMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 });
  disposables.push(plumbGeo, plumbMat);
  const plumbLine = new THREE.Line(plumbGeo, plumbMat);
  plumbLine.frustumCulled = false;
  plumbLine.visible = false;
  root.add(plumbLine);

  const reticleGeo = new THREE.RingGeometry(0.055, 0.09, 24);
  const reticleMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
  });
  const comDotGeo = new THREE.SphereGeometry(0.042, 14, 12);
  const comDotMat = new THREE.MeshBasicMaterial({ color: 0x67e8f9 });
  disposables.push(reticleGeo, reticleMat, comDotGeo, comDotMat);
  const reticleMesh = new THREE.Mesh(reticleGeo, reticleMat);
  reticleMesh.visible = false;
  root.add(reticleMesh);
  const comDotMesh = new THREE.Mesh(comDotGeo, comDotMat);
  comDotMesh.visible = false;
  root.add(comDotMesh);

  const fillPositions = new Float32Array(MAX_HULL_VERTS * 3 * 3);
  const fillGeo = new THREE.BufferGeometry();
  fillGeo.setAttribute('position', new THREE.BufferAttribute(fillPositions, 3));
  fillGeo.setDrawRange(0, 0);
  const fillMat = new THREE.MeshBasicMaterial({
    color: SUPPORT_SAFE_COLOR,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
  });
  const edgePositions = new Float32Array((MAX_HULL_VERTS + 1) * 3);
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute('position', new THREE.BufferAttribute(edgePositions, 3));
  edgeGeo.setDrawRange(0, 0);
  const edgeMat = new THREE.LineBasicMaterial({ color: SUPPORT_SAFE_COLOR, transparent: true, opacity: 0.92 });
  disposables.push(fillGeo, fillMat, edgeGeo, edgeMat);
  const fillMesh = new THREE.Mesh(fillGeo, fillMat);
  fillMesh.frustumCulled = false;
  fillMesh.visible = false;
  root.add(fillMesh);
  const edgeLine = new THREE.Line(edgeGeo, edgeMat);
  edgeLine.frustumCulled = false;
  edgeLine.visible = false;
  root.add(edgeLine);

  const footX = new Float32Array(MAX_FEET);
  const footY = new Float32Array(MAX_FEET);
  const idxScratch = new Int32Array(MAX_FEET);
  const lowerScratch = new Int32Array(MAX_FEET);
  const upperScratch = new Int32Array(MAX_FEET);
  const hullX = new Float32Array(MAX_HULL_VERTS);
  const hullY = new Float32Array(MAX_HULL_VERTS);

  const hide = () => {
    plumbLine.visible = false;
    reticleMesh.visible = false;
    comDotMesh.visible = false;
    fillMesh.visible = false;
    edgeLine.visible = false;
  };

  const drawHull = (hCount: number) => {
    if (hCount >= 3) {
      // Triangle fan around hull vertex 0.
      let v = 0;
      for (let i = 1; i < hCount - 1; i++) {
        v = writeFloorVertex(fillPositions, v, hullX[0], hullY[0], 0.013);
        v = writeFloorVertex(fillPositions, v, hullX[i], hullY[i], 0.013);
        v = writeFloorVertex(fillPositions, v, hullX[i + 1], hullY[i + 1], 0.013);
      }
      fillGeo.setDrawRange(0, (hCount - 2) * 3);
      (fillGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      fillMesh.visible = true;
    } else {
      fillMesh.visible = false;
    }

    if (hCount >= 2) {
      let e = 0;
      for (let i = 0; i <= hCount; i++) {
        const k = i % hCount;
        e = writeFloorVertex(edgePositions, e, hullX[k], hullY[k], 0.016);
      }
      edgeGeo.setDrawRange(0, hCount + 1);
      (edgeGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      edgeLine.visible = true;
    } else {
      edgeLine.visible = false;
    }
  };

  return {
    /** `prev` is non-null only when the frames form one continuous step chain (see canInterpolate). */
    update(frame: SimFrame3D, prev: SimFrame3D | null, alpha: number, show: boolean): void {
      if (!show) {
        hide();
        return;
      }
      const pc = prev ? prev.comPos : frame.comPos;
      const a = prev ? alpha : 1;
      const cx = lerp(pc[0], frame.comPos[0], a);
      const cy = lerp(pc[1], frame.comPos[1], a);
      const cz = lerp(pc[2], frame.comPos[2], a);

      plumbPositions[0] = cx;
      plumbPositions[1] = cy;
      plumbPositions[2] = cz;
      plumbPositions[3] = cx;
      plumbPositions[4] = cy;
      plumbPositions[5] = 0.012;
      (plumbGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      plumbLine.visible = true;

      reticleMesh.position.set(cx, cy, 0.015);
      reticleMesh.visible = true;
      comDotMesh.position.set(cx, cy, cz);
      comDotMesh.visible = true;

      let fCount = 0;
      const feet = frame.footPositions;
      for (let i = 0; i < feet.length && fCount < MAX_FEET; i++) {
        if (feet[i][2] < FOOT_CONTACT_Z) {
          footX[fCount] = feet[i][0];
          footY[fCount] = feet[i][1];
          fCount++;
        }
      }

      const hCount = computeConvexHull2D(footX, footY, fCount, idxScratch, lowerScratch, upperScratch, hullX, hullY);
      const inside = isPointInsideConvexPolygon(cx, cy, hullX, hullY, hCount);
      const polyColor = inside ? SUPPORT_SAFE_COLOR : SUPPORT_WARN_COLOR;
      fillMat.color.copy(polyColor);
      edgeMat.color.copy(polyColor);
      reticleMat.color.copy(polyColor);
      drawHull(hCount);
    },
  };
}
