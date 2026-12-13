import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ROBOT_META_3D, type CameraMode3D, type RobotId3D } from '../../types/rl3d';

export interface CameraFocusInput {
  /** Interpolated main-robot torso in MuJoCo coordinates. */
  torso: THREE.Vector3;
  /** Mean torso x over every visible robot (main + arena lanes). */
  packCenterX: number;
  arenaOn: boolean;
  robotId: RobotId3D;
  mode: CameraMode3D;
  dt: number;
}

/**
 * Perspective camera + OrbitControls with four framings. Chase / hero / side ease toward a target pose
 * that follows the robot (or the pack centre in the arena); orbit keeps the user's view and translates
 * it with the robot. Episode resets glide back instead of snapping.
 */
export function createCameraRig(canvas: HTMLCanvasElement, width: number, height: number, mode: CameraMode3D) {
  const camera = new THREE.PerspectiveCamera(46, width / height, 0.08, 120);
  camera.position.set(-2.6, 1.85, 2.35);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.minDistance = 1.1;
  controls.maxDistance = 16;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.target.set(0.4, 0.45, 0);
  controls.enabled = mode === 'orbit';

  const desiredCam = new THREE.Vector3();
  const desiredTarget = new THREE.Vector3();
  const camTarget = new THREE.Vector3(0.4, 0.45, 0);
  let prevX = 0;
  let prevZ = 0;
  let hasPrev = false;
  let resetGlide = 0;
  let orbitShiftX = 0;
  let orbitShiftZ = 0;
  let arenaFocusX = 0;

  /** Focus point in Three.js coordinates (x = MuJoCo x, y = MuJoCo z, z = -MuJoCo y). */
  const computeFocus = ({ torso, packCenterX, arenaOn, robotId, dt }: CameraFocusInput) => {
    if (arenaOn) {
      arenaFocusX += (packCenterX - arenaFocusX) * (1 - Math.exp(-4 * dt));
      if (Math.abs(packCenterX - arenaFocusX) > 6) arenaFocusX = packCenterX;
    } else {
      arenaFocusX = torso.x;
    }
    return {
      rx: arenaOn ? arenaFocusX : torso.x,
      ry: arenaOn ? ROBOT_META_3D[robotId].nominalTorsoZ : torso.z,
      rz: arenaOn ? 0 : -torso.y,
    };
  };

  const followOrbit = (rx: number, ry: number, rz: number, dt: number) => {
    if (hasPrev) {
      const dx = rx - prevX;
      const dz = rz - prevZ;
      if (Math.abs(dx) < 2.5 && Math.abs(dz) < 2.5) {
        controls.target.x += dx;
        controls.target.z += dz;
        camera.position.x += dx;
        camera.position.z += dz;
      } else {
        // Teleport: queue the jump and glide the rig there over ~1 s.
        orbitShiftX += dx;
        orbitShiftZ += dz;
      }
    } else {
      controls.target.set(rx, Math.max(0.35, ry * 0.7), rz);
    }
    if (orbitShiftX !== 0 || orbitShiftZ !== 0) {
      const k = 1 - Math.exp(-3.2 * dt);
      const sx = Math.abs(orbitShiftX) < 1e-3 ? orbitShiftX : orbitShiftX * k;
      const sz = Math.abs(orbitShiftZ) < 1e-3 ? orbitShiftZ : orbitShiftZ * k;
      controls.target.x += sx;
      controls.target.z += sz;
      camera.position.x += sx;
      camera.position.z += sz;
      orbitShiftX -= sx;
      orbitShiftZ -= sz;
    }
    controls.update();
  };

  const setFramingGoal = (mode: CameraMode3D, arenaOn: boolean, rx: number, ry: number, rz: number, heightBias: number) => {
    if (arenaOn) {
      if (mode === 'chase') {
        desiredCam.set(rx - 3.4, 3.1 + heightBias, 5.6);
        desiredTarget.set(rx + 1.0, 0.35, 0);
      } else if (mode === 'hero') {
        desiredCam.set(rx + 3.4, 2.6 + heightBias, 5.2);
        desiredTarget.set(rx + 0.2, 0.35, 0);
      } else {
        desiredCam.set(rx + 0.4, 2.2 + heightBias, 6.6);
        desiredTarget.set(rx + 0.4, 0.35, 0);
      }
    } else if (mode === 'chase') {
      desiredCam.set(rx - 2.65, Math.max(1.2, ry + 1.15 + heightBias), rz + 2.25);
      desiredTarget.set(rx + 0.65, Math.max(0.32, ry * 0.75 + 0.1), rz);
    } else if (mode === 'hero') {
      desiredCam.set(rx + 2.45, Math.max(1.05, ry + 0.85 + heightBias), rz + 2.35);
      desiredTarget.set(rx + 0.15, Math.max(0.32, ry * 0.75 + 0.08), rz);
    } else {
      // Side profile.
      desiredCam.set(rx + 0.35, Math.max(0.95, ry + 0.55 + heightBias), rz + 3.45);
      desiredTarget.set(rx + 0.35, Math.max(0.32, ry * 0.75 + 0.08), rz);
    }
  };

  return {
    camera,
    controls,
    resize(w: number, h: number): void {
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    },
    computeFocus,
    /** Moves the camera toward the framing for `mode` around the focus point returned by computeFocus(). */
    follow(focus: { rx: number; ry: number; rz: number }, input: CameraFocusInput): void {
      const { rx, ry, rz } = focus;
      const { mode, arenaOn, robotId, dt } = input;
      if (hasPrev && rx - prevX < -0.8) resetGlide = 0.9;
      resetGlide = Math.max(0, resetGlide - dt);
      const heightBias = robotId === 'humanoid3d' ? 0.38 : 0.0;
      const camAlpha = 1 - Math.exp(-(resetGlide > 0 ? 3.2 : 6.5) * dt);

      if (mode === 'orbit') {
        followOrbit(rx, ry, rz, dt);
      } else {
        orbitShiftX = 0;
        orbitShiftZ = 0;
        setFramingGoal(mode, arenaOn, rx, ry, rz, heightBias);
        camera.position.lerp(desiredCam, camAlpha);
        camTarget.lerp(desiredTarget, camAlpha);
        camera.lookAt(camTarget);
        controls.target.copy(camTarget);
      }
      prevX = rx;
      prevZ = rz;
      hasPrev = true;
    },
  };
}
