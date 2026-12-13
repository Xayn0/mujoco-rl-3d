import * as THREE from 'three';
import { ROBOT_META_3D, type GeomVisualSpec, type RobotId3D, type SimFrame3D } from '../../types/rl3d';
import {
  LED_ALERT_COLOR,
  NEG_TORQUE_COLOR,
  POS_TORQUE_COLOR,
  ROBOT_ENV_INTENSITY,
  SHADOW_FOOTPRINT,
  STUDIO_LED_COLOR,
  TELEPORT_SQ,
  lerp,
  type Disposable,
} from './constants';
import { buildGeomGeometry, buildGeomMaterial, isBrightRgba } from './geomMeshes';

interface GeomMeshRecord {
  spec: GeomVisualSpec;
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial;
  glowColor: THREE.Color;
  glowIntensity: number;
}

/** One rendered robot (+ optional terrain copy) driven by a MuJoCo frame stream. */
export interface RobotRig {
  group: THREE.Group;
  records: GeomMeshRecord[];
  ledMaterial: THREE.MeshStandardMaterial;
  shadowMaterial: THREE.MeshBasicMaterial;
  shadow: THREE.Mesh;
  owned: Disposable[];
}

/** GPU resources shared by every rig on the stage (created once per mount). */
export interface SharedRigAssets {
  knuckleGeo: THREE.SphereGeometry;
  knuckleMat: THREE.MeshStandardMaterial;
  shadowGeo: THREE.PlaneGeometry;
  shadowTex: THREE.Texture | null;
  /** Studio IBL applied per robot material (scene.environment would also light up the dark floor). */
  envMap: THREE.Texture | null;
}

/** True when prev -> curr is one continuous physics step chain (no reset / env swap in between). */
export function canInterpolate(prev: SimFrame3D | null, curr: SimFrame3D): prev is SimFrame3D {
  return (
    prev !== null &&
    prev !== curr &&
    prev.geomPositions.length === curr.geomPositions.length &&
    prev.geomQuaternions.length === curr.geomQuaternions.length &&
    curr.step > prev.step &&
    curr.step - prev.step <= 4
  );
}

/** Adds an LED strip shaped to the torso primitive (box: two strips, sphere: ring, capsule: chest band). */
function addTorsoLeds(torso: GeomMeshRecord, ledMaterial: THREE.MeshStandardMaterial, owned: Disposable[]): void {
  const [sx, sy, sz] = torso.spec.size;
  const addLed = (geo: THREE.BufferGeometry, x: number, y: number, z: number) => {
    owned.push(geo);
    const led = new THREE.Mesh(geo, ledMaterial);
    led.position.set(x, y, z);
    torso.mesh.add(led);
  };
  if (torso.spec.shape === 'box') {
    const strip = () => new THREE.BoxGeometry(sx * 1.55, 0.016, 0.008);
    addLed(strip(), 0, sy - 0.026, sz + 0.002);
    addLed(strip(), 0, -(sy - 0.026), sz + 0.002);
  } else if (torso.spec.shape === 'sphere') {
    const z = sx * 0.74;
    const ringR = Math.sqrt(Math.max(0, sx * sx - z * z)) + 0.004;
    addLed(new THREE.TorusGeometry(ringR, 0.009, 8, 40), 0, 0, z);
  } else {
    addLed(new THREE.BoxGeometry(0.008, sx * 1.15, 0.016), sx + 0.002, 0, sy * 0.25);
  }
}

/** Builds one mesh per MuJoCo geom (ground plane excluded), plus LEDs, joint knuckles and a contact shadow. */
export function createRobotRig(
  specs: GeomVisualSpec[],
  robot: RobotId3D,
  shared: SharedRigAssets,
  opts: { includeBalls: boolean; tint?: THREE.Color },
): RobotRig {
  const group = new THREE.Group();
  const records: GeomMeshRecord[] = [];
  const owned: Disposable[] = [];

  const ledMaterial = new THREE.MeshStandardMaterial({
    color: 0x0b1220,
    metalness: 0.2,
    roughness: 0.2,
    emissive: opts.tint ?? STUDIO_LED_COLOR,
    emissiveIntensity: 1.6,
    toneMapped: false,
  });
  owned.push(ledMaterial);

  let primaryTorso: GeomMeshRecord | null = null;
  for (const spec of specs) {
    if (spec.shape === 'plane' || spec.role === 'ground') continue;
    if (spec.role === 'ball' && !opts.includeBalls) continue;
    const geometry = buildGeomGeometry(spec);
    const material = buildGeomMaterial(spec);
    if (shared.envMap && spec.role !== 'obstacle') {
      material.envMap = shared.envMap;
      material.envMapIntensity = ROBOT_ENV_INTENSITY;
    }
    if (opts.tint && (spec.role === 'torso' || spec.role === 'sensor')) {
      material.emissive.copy(opts.tint);
      material.emissiveIntensity = spec.role === 'sensor' ? 1.6 : isBrightRgba(spec.rgba) ? 0.16 : 0.3;
    }
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = spec.role !== 'sensor' && spec.role !== 'obstacle';
    mesh.receiveShadow = true;
    if (spec.role === 'ball') mesh.visible = false;

    // Metallic spherical knuckle at every capsule limb's proximal (joint) end.
    if (spec.role === 'limb' && spec.shape === 'capsule') {
      const knuckle = new THREE.Mesh(shared.knuckleGeo, shared.knuckleMat);
      knuckle.scale.setScalar(Math.max(0.02, spec.size[0] * 1.24));
      knuckle.position.set(0, 0, -spec.size[1]);
      knuckle.castShadow = true;
      mesh.add(knuckle);
    }

    group.add(mesh);
    const rec: GeomMeshRecord = {
      spec,
      mesh,
      material,
      glowColor: material.emissive.clone(),
      glowIntensity: material.emissiveIntensity,
    };
    records.push(rec);
    if (spec.role === 'torso' && !primaryTorso) primaryTorso = rec;
  }

  if (primaryTorso) addTorsoLeds(primaryTorso, ledMaterial, owned);

  // Soft dynamic contact-disc shadow under the torso.
  const shadowMaterial = new THREE.MeshBasicMaterial({
    color: 0x000000,
    map: shared.shadowTex ?? undefined,
    transparent: true,
    opacity: shared.shadowTex ? 0.75 : 0.25,
    depthWrite: false,
  });
  owned.push(shadowMaterial);
  const shadow = new THREE.Mesh(shared.shadowGeo, shadowMaterial);
  shadow.renderOrder = 1;
  shadow.scale.setScalar(SHADOW_FOOTPRINT[robot]);
  group.add(shadow);

  return { group, records, ledMaterial, shadowMaterial, shadow, owned };
}

export function disposeRobotRig(rig: RobotRig): void {
  rig.group.removeFromParent();
  for (const rec of rig.records) {
    rec.mesh.geometry.dispose();
    rec.material.dispose();
  }
  rig.records = [];
  for (const d of rig.owned) d.dispose();
  rig.owned = [];
}

const scratchQa = new THREE.Quaternion();
const scratchQb = new THREE.Quaternion();

/** Torque glow: cyan for positive, rose for negative actuation, brightness eased toward |action|. */
function updateTorqueGlow(rec: GeomMeshRecord, curr: SimFrame3D, glowK: number, t: number): void {
  if (rec.spec.actuatorIndex !== undefined) {
    const aIdx = rec.spec.actuatorIndex;
    const tq = aIdx < curr.actuatorTorques.length ? curr.actuatorTorques[aIdx] : 0;
    const actVal = aIdx < curr.nnActions.length ? curr.nnActions[aIdx] : 0;
    const signedSignal = Math.abs(tq) > 0.05 ? tq : actVal;
    const target = signedSignal >= 0 ? POS_TORQUE_COLOR : NEG_TORQUE_COLOR;
    const mag = Math.min(1.55, 0.08 + Math.abs(actVal) * 0.75 + Math.min(0.75, Math.abs(tq) * 0.04));
    rec.glowColor.lerp(target, glowK);
    rec.glowIntensity += (mag - rec.glowIntensity) * glowK;
    rec.material.emissive.copy(rec.glowColor);
    rec.material.emissiveIntensity = rec.glowIntensity;
  } else if (rec.spec.role === 'sensor') {
    // Breathing visor.
    rec.material.emissiveIntensity = 1.35 + 0.45 * Math.sin(t * 3.1);
  }
}

/**
 * Poses every geom of `rig` at alpha between prev and curr (lerp positions, hemisphere-corrected slerp
 * rotations) and eases the torque glow. Writes the interpolated torso position into `outTorso`.
 */
export function poseRobotRig(
  rig: RobotRig,
  prev: SimFrame3D | null,
  curr: SimFrame3D,
  alpha: number,
  dt: number,
  t: number,
  ledColor: THREE.Color,
  robot: RobotId3D,
  outTorso: THREE.Vector3,
): void {
  const interp = canInterpolate(prev, curr);
  const pos = curr.geomPositions;
  const quat = curr.geomQuaternions;
  const ppos = interp ? prev.geomPositions : pos;
  const pquat = interp ? prev.geomQuaternions : quat;
  const glowK = 1 - Math.exp(-14 * dt);
  const records = rig.records;

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    const g = rec.spec.geomIndex;
    const p3 = g * 3;
    const q4 = g * 4;
    if (p3 + 2 >= pos.length || q4 + 3 >= quat.length) continue;

    let gx = pos[p3];
    let gy = pos[p3 + 1];
    let gz = pos[p3 + 2];

    if (rec.spec.role === 'ball') {
      const visible = gz >= -1.0;
      rec.mesh.visible = visible;
      if (!visible) continue;
    }

    scratchQb.set(quat[q4 + 1], quat[q4 + 2], quat[q4 + 3], quat[q4]);
    let blended = false;
    if (interp && alpha < 1) {
      const px = ppos[p3];
      const py = ppos[p3 + 1];
      const pz = ppos[p3 + 2];
      const dx = gx - px;
      const dy = gy - py;
      const dz = gz - pz;
      // Teleports (fired balls, resets) snap instead of streaking across the stage.
      if (dx * dx + dy * dy + dz * dz < TELEPORT_SQ) {
        gx = px + dx * alpha;
        gy = py + dy * alpha;
        gz = pz + dz * alpha;
        scratchQa.set(pquat[q4 + 1], pquat[q4 + 2], pquat[q4 + 3], pquat[q4]);
        // Canonical hemisphere: q and -q are the same rotation; take the short arc.
        if (scratchQa.dot(scratchQb) < 0) scratchQa.set(-scratchQa.x, -scratchQa.y, -scratchQa.z, -scratchQa.w);
        rec.mesh.quaternion.slerpQuaternions(scratchQa, scratchQb, alpha);
        blended = true;
      }
    }
    if (!blended) rec.mesh.quaternion.copy(scratchQb);
    rec.mesh.position.set(gx, gy, gz);
    updateTorqueGlow(rec, curr, glowK, t);
  }

  const tp = curr.torsoPos;
  if (interp && alpha < 1) {
    const pp = prev.torsoPos;
    const dx = tp[0] - pp[0];
    const dy = tp[1] - pp[1];
    const dz = tp[2] - pp[2];
    if (dx * dx + dy * dy + dz * dz < TELEPORT_SQ) {
      outTorso.set(lerp(pp[0], tp[0], alpha), lerp(pp[1], tp[1], alpha), lerp(pp[2], tp[2], alpha));
    } else {
      outTorso.set(tp[0], tp[1], tp[2]);
    }
  } else {
    outTorso.set(tp[0], tp[1], tp[2]);
  }

  // Status LED: lane colour while healthy, pulsing red while the episode is resetting.
  rig.ledMaterial.emissive.copy(curr.alive ? ledColor : LED_ALERT_COLOR);
  rig.ledMaterial.emissiveIntensity = curr.alive ? 1.5 + 0.5 * Math.sin(t * 4.2) : 1.2 + 1.1 * Math.abs(Math.sin(t * 9));

  // Contact disc: tighter and darker when the torso rides low, softer as it lifts.
  const nominal = ROBOT_META_3D[robot].nominalTorsoZ;
  const lift = Math.max(-0.3, Math.min(1.2, outTorso.z - nominal));
  const s = SHADOW_FOOTPRINT[robot] * (1 + lift * 0.55);
  rig.shadow.position.set(outTorso.x, outTorso.y, 0.004);
  rig.shadow.scale.set(s, s * 0.82, 1);
  rig.shadowMaterial.opacity = Math.max(0.12, Math.min(0.78, 0.72 - lift * 0.6));
}
