import * as THREE from 'three';
import { ALGO_ARENA_LANES, ARENA_MAIN_ALGORITHM, type ArenaLaneView } from '../../rl/algoArena';
import type { GeomVisualSpec, RobotId3D } from '../../types/rl3d';
import type { Disposable } from './constants';
import { createRobotRig, disposeRobotRig, poseRobotRig, type RobotRig, type SharedRigAssets } from './robotRig';
import { createNameTagTexture } from './textures';

/** Extra arena robot (ARS / OpenAI-ES) rendered beside the main Sep-CMA-ES robot. */
export interface LaneRig {
  algorithm: ArenaLaneView['algorithm'];
  color: THREE.Color;
  rig: RobotRig;
  tag: THREE.Sprite | null;
}

export const MAIN_LANE = ALGO_ARENA_LANES.find((l) => l.algorithm === ARENA_MAIN_ALGORITHM)!;

const TAG_HEIGHT_ABOVE_TORSO = 0.62;
const scratchWorld = new THREE.Vector3();

/** Keeps a floating name tag at a constant on-screen size regardless of camera distance. */
export function scaleTagForCamera(tag: THREE.Sprite, camera: THREE.Camera, mjX: number, mjY: number, mjZ: number): void {
  scratchWorld.set(mjX, mjZ, -mjY);
  const dist = Math.min(14, Math.max(0.8, camera.position.distanceTo(scratchWorld)));
  const h = 0.044 * dist;
  tag.scale.set(h * 4, h, 1);
}

/** Floating "Sep-CMA-ES" tag above the main robot, shown only in the arena. */
export function createMainLaneTag(root: THREE.Group, disposables: Disposable[]) {
  const tex = createNameTagTexture(MAIN_LANE.label, MAIN_LANE.color);
  const mat = new THREE.SpriteMaterial({ map: tex ?? undefined, transparent: true, depthWrite: false });
  if (tex) disposables.push(tex);
  disposables.push(mat);
  const tag = new THREE.Sprite(mat);
  tag.scale.set(0.84, 0.21, 1);
  tag.visible = false;
  root.add(tag);
  return {
    color: new THREE.Color(MAIN_LANE.color),
    update(arenaOn: boolean, torso: THREE.Vector3, camera: THREE.Camera): void {
      tag.visible = arenaOn;
      if (!arenaOn) return;
      const z = torso.z + TAG_HEIGHT_ABOVE_TORSO;
      tag.position.set(torso.x, torso.y, z);
      scaleTagForCamera(tag, camera, torso.x, torso.y, z);
    },
  };
}

/** Builds tinted rigs (no balls) for every non-main lane, offset to the lane's y and initially hidden. */
export function createLaneRigs(
  geomSpecs: GeomVisualSpec[],
  robot: RobotId3D,
  shared: SharedRigAssets,
  root: THREE.Group,
): LaneRig[] {
  const robotSpecs = geomSpecs.filter((s) => s.role !== 'ball');
  const lanes: LaneRig[] = [];
  for (const lane of ALGO_ARENA_LANES) {
    if (lane.algorithm === ARENA_MAIN_ALGORITHM) continue;
    const color = new THREE.Color(lane.color);
    const rig = createRobotRig(robotSpecs, robot, shared, { includeBalls: false, tint: color });
    rig.group.position.y = lane.laneY;
    rig.group.visible = false;
    root.add(rig.group);
    const tagTex = createNameTagTexture(lane.label, lane.color);
    let tag: THREE.Sprite | null = null;
    if (tagTex) {
      tag = new THREE.Sprite(new THREE.SpriteMaterial({ map: tagTex, transparent: true, depthWrite: false }));
      tag.scale.set(0.84, 0.21, 1);
      tag.visible = false;
      rig.group.add(tag);
    }
    lanes.push({ algorithm: lane.algorithm, color, rig, tag });
  }
  return lanes;
}

export function disposeLaneRigs(lanes: LaneRig[]): void {
  for (const lr of lanes) {
    disposeRobotRig(lr.rig);
    lr.tag?.material.map?.dispose();
    lr.tag?.material.dispose();
    lr.tag?.removeFromParent();
  }
}

const laneTorso = new THREE.Vector3();

/**
 * Poses every lane rig from its live view (hidden when the lane has no frame yet) and returns the sum
 * and count of the lane torso x positions, for the camera's pack-centre focus.
 */
export function poseLaneRigs(
  lanes: LaneRig[],
  views: ArenaLaneView[] | null,
  camera: THREE.Camera,
  alpha: number,
  dt: number,
  t: number,
  robotId: RobotId3D,
): { sumX: number; count: number } {
  let sumX = 0;
  let count = 0;
  for (const lr of lanes) {
    const view = views?.find((v) => v.algorithm === lr.algorithm) ?? null;
    if (!view || !view.frame) {
      lr.rig.group.visible = false;
      if (lr.tag) lr.tag.visible = false;
      continue;
    }
    lr.rig.group.visible = true;
    poseRobotRig(lr.rig, view.prevFrame, view.frame, alpha, dt, t, lr.color, robotId, laneTorso);
    if (lr.tag) {
      const z = laneTorso.z + TAG_HEIGHT_ABOVE_TORSO;
      lr.tag.visible = true;
      lr.tag.position.set(laneTorso.x, laneTorso.y, z);
      scaleTagForCamera(lr.tag, camera, laneTorso.x, lr.rig.group.position.y + laneTorso.y, z);
    }
    sumX += laneTorso.x;
    count += 1;
  }
  return { sumX, count };
}
