import * as THREE from 'three';
import type { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ROBOT_META_3D, type CameraMode3D, type PerturbTool3D, type RobotId3D, type SimFrame3D } from '../../types/rl3d';

type Vec3 = [number, number, number];

export interface PointerToolsOptions {
  canvas: HTMLCanvasElement;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  mujocoRoot: THREE.Object3D;
  getFrame: () => SimFrame3D | null;
  getRobot: () => RobotId3D;
  getTool: () => PerturbTool3D;
  getCameraMode: () => CameraMode3D;
  onFireBall: (origin: Vec3, target: Vec3) => void;
  onSpringTug: (target: Vec3 | null) => void;
  onImpactMarker: (x: number, y: number) => void;
}

/** Max pointer travel (px) for a press/release to count as a cannon click rather than an orbit drag. */
const CLICK_SLOP_PX = 6;
/** Balls spawn this far from the aim point, toward the camera. */
const CANNON_STANDOFF = 2.8;
const MIN_TUG_HEIGHT = 0.25;

/**
 * Canvas pointer handling for the perturbation tools: a click with the cannon fires a ball from the
 * camera side at the clicked point; dragging with the spring tug pulls the torso toward the cursor.
 * Picks are made on the camera-facing plane through the robot torso.
 */
export function attachPointerTools(opts: PointerToolsOptions) {
  const { canvas, camera, controls, mujocoRoot } = opts;
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const plane = new THREE.Plane();
  const hitWorld = new THREE.Vector3();
  const hitLocal = new THREE.Vector3();
  const camLocal = new THREE.Vector3();
  const torsoWorld = new THREE.Vector3();
  const camDir = new THREE.Vector3();

  let pointerDown: { x: number; y: number; id: number } | null = null;
  let draggingTug = false;
  let tugTarget: Vec3 | null = null;

  const raycastToTorsoPlane = (clientX: number, clientY: number): Vec3 | null => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    ndc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);

    const f = opts.getFrame();
    if (f) torsoWorld.set(f.torsoPos[0], f.torsoPos[1], f.torsoPos[2]);
    else torsoWorld.set(0, 0, ROBOT_META_3D[opts.getRobot()].nominalTorsoZ);
    mujocoRoot.localToWorld(torsoWorld);

    camera.getWorldDirection(camDir);
    plane.setFromNormalAndCoplanarPoint(camDir, torsoWorld);
    if (!raycaster.ray.intersectPlane(plane, hitWorld)) return null;

    hitLocal.copy(hitWorld);
    mujocoRoot.worldToLocal(hitLocal);
    return [hitLocal.x, hitLocal.y, hitLocal.z];
  };

  const updateTug = (clientX: number, clientY: number) => {
    const hit = raycastToTorsoPlane(clientX, clientY);
    if (!hit) return;
    tugTarget = [hit[0], hit[1], Math.max(MIN_TUG_HEIGHT, hit[2])];
    opts.onSpringTug(tugTarget);
  };

  const fireAt = (target: Vec3) => {
    camLocal.copy(camera.position);
    mujocoRoot.worldToLocal(camLocal);
    const dx = camLocal.x - target[0];
    const dy = camLocal.y - target[1];
    const dz = camLocal.z - target[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    const origin: Vec3 = [
      target[0] + (dx / len) * CANNON_STANDOFF,
      target[1] + (dy / len) * CANNON_STANDOFF,
      Math.max(0.45, target[2] + (dz / len) * CANNON_STANDOFF),
    ];
    opts.onFireBall(origin, target);
    opts.onImpactMarker(target[0], target[1]);
  };

  const endTug = (e: PointerEvent) => {
    if (!draggingTug) return;
    draggingTug = false;
    tugTarget = null;
    opts.onSpringTug(null);
    controls.enabled = opts.getCameraMode() === 'orbit';
    try {
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    } catch {
      // Synthetic test events have no capturable pointer.
    }
  };

  const onPointerDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    pointerDown = { x: e.clientX, y: e.clientY, id: e.pointerId };
    if (opts.getTool() !== 'tug') return;
    draggingTug = true;
    controls.enabled = false;
    try {
      canvas.setPointerCapture(e.pointerId);
    } catch {
      // Synthetic test events have no capturable pointer.
    }
    updateTug(e.clientX, e.clientY);
  };

  const onPointerMove = (e: PointerEvent) => {
    if (draggingTug) updateTug(e.clientX, e.clientY);
  };

  const onPointerUp = (e: PointerEvent) => {
    if (draggingTug) {
      endTug(e);
      pointerDown = null;
      return;
    }
    if (opts.getTool() === 'cannon' && pointerDown && pointerDown.id === e.pointerId) {
      if (Math.hypot(e.clientX - pointerDown.x, e.clientY - pointerDown.y) < CLICK_SLOP_PX) {
        const target = raycastToTorsoPlane(e.clientX, e.clientY);
        if (target) fireAt(target);
      }
    }
    pointerDown = null;
  };

  const onPointerCancel = (e: PointerEvent) => {
    endTug(e);
    pointerDown = null;
  };

  canvas.addEventListener('pointerdown', onPointerDown);
  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('pointercancel', onPointerCancel);

  return {
    isDraggingTug: () => draggingTug,
    tugTarget: () => tugTarget,
    dispose(): void {
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointercancel', onPointerCancel);
    },
  };
}
