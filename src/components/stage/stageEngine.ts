import * as THREE from 'three';
import type { RefObject } from 'react';
import type { ArenaLaneView } from '../../rl/algoArena';
import type { EvolutionStoryRuntime } from '../../rl/evolutionStory';
import type {
  CameraMode3D,
  CreatorConfig3D,
  GeomVisualSpec,
  PerturbTool3D,
  RobotId3D,
  SimFrame3D,
} from '../../types/rl3d';
import { createLaneRigs, createMainLaneTag, disposeLaneRigs, poseLaneRigs, type LaneRig } from './arenaLanes';
import { createCameraRig } from './cameraRig';
import { ROBOT_ENV_INTENSITY, STUDIO_LED_COLOR, type Disposable } from './constants';
import { createComSupportOverlay } from './overlays/comSupport';
import { createComTrail } from './overlays/comTrail';
import { createForceArrows } from './overlays/forceArrows';
import { createBallImpactDetector, createShockwaves } from './overlays/shockwaves';
import { createSpringTether } from './overlays/springTether';
import { attachPointerTools } from './pointerTools';
import { canInterpolate, createRobotRig, disposeRobotRig, poseRobotRig, type RobotRig, type SharedRigAssets } from './robotRig';
import { createStageEnvironment, createStageRenderer, createStudioEnvMap } from './stageEnvironment';
import { createStoryOverlay } from './storyOverlay';
import { createContactShadowTexture } from './textures';

/** Imperative stage handle: synchronous render + PNG capture with preserveDrawingBuffer disabled. */
export interface StageApi {
  captureFramePng: () => Promise<Blob | null>;
  renderNow: () => void;
}

/** Latest React props, read by the render loop and pointer handlers without re-binding them. */
export interface StageLiveState {
  robot: RobotId3D;
  cameraMode: CameraMode3D;
  perturbTool: PerturbTool3D;
  creatorConfig: CreatorConfig3D;
  arenaActive: boolean;
  onFireBall: (origin: [number, number, number], target: [number, number, number]) => void;
  onSpringTug: (target: [number, number, number] | null) => void;
}

export interface StageInputs {
  live: RefObject<StageLiveState>;
  frameRef: RefObject<SimFrame3D | null>;
  prevFrameRef: RefObject<SimFrame3D | null>;
  interpAlphaRef: RefObject<number>;
  storyRef: RefObject<EvolutionStoryRuntime | null>;
  arenaLanesRef: RefObject<ArenaLaneView[] | null>;
}

export interface StageEngine {
  api: StageApi;
  /** Rebuilds the main robot (and terrain) meshes from new geom specs. */
  setRobotGeoms: (specs: GeomVisualSpec[], robot: RobotId3D) => void;
  /** Removes any arena lane robots, then builds new ones when `active`. */
  setArenaLanes: (active: boolean, specs: GeomVisualSpec[], robot: RobotId3D) => void;
  triggerShockwave: (x: number, y: number) => void;
  /** Advances every visual (interpolated poses, overlays, camera) by `dt` seconds at time `t`. */
  update: (dt: number, t: number) => void;
  render: () => void;
  dispose: () => void;
}

function createSharedRigAssets(envMap: THREE.Texture | null, disposables: Disposable[]): SharedRigAssets {
  const shared: SharedRigAssets = {
    knuckleGeo: new THREE.SphereGeometry(1, 18, 14),
    knuckleMat: new THREE.MeshStandardMaterial({
      color: 0xd5dce6,
      metalness: 0.9,
      roughness: 0.2,
      envMap,
      envMapIntensity: ROBOT_ENV_INTENSITY * 1.4,
    }),
    shadowGeo: new THREE.PlaneGeometry(1, 1),
    shadowTex: createContactShadowTexture(),
    envMap,
  };
  disposables.push(shared.knuckleGeo, shared.knuckleMat, shared.shadowGeo);
  if (shared.shadowTex) disposables.push(shared.shadowTex);
  return shared;
}

/**
 * Builds the Three.js stage that mirrors the MuJoCo simulation: renderer, environment, robot rigs,
 * overlays, camera and pointer tools. Returns null when WebGL is unavailable.
 */
export function createStageEngine(
  canvas: HTMLCanvasElement,
  container: HTMLElement,
  inputs: StageInputs,
): StageEngine | null {
  const renderer = createStageRenderer(canvas);
  if (!renderer) return null;
  const { live, frameRef, prevFrameRef, interpAlphaRef, storyRef, arenaLanesRef } = inputs;
  const disposables: Disposable[] = [];

  const scene = new THREE.Scene();
  const envMap = createStudioEnvMap(renderer, disposables);
  const initW = Math.max(1, container.clientWidth || 720);
  const initH = Math.max(1, container.clientHeight || 480);
  renderer.setSize(initW, initH, false);

  const cameraRig = createCameraRig(canvas, initW, initH, live.current.cameraMode);
  const { camera, controls } = cameraRig;
  const env = createStageEnvironment(scene, disposables);
  const root = env.mujocoRoot;
  const shared = createSharedRigAssets(envMap, disposables);
  const mainTag = createMainLaneTag(root, disposables);
  const forceArrows = createForceArrows(root, disposables);
  const comSupport = createComSupportOverlay(root, disposables);
  const trail = createComTrail(root, disposables);
  const shockwaves = createShockwaves(root, disposables);
  const tether = createSpringTether(root, disposables);
  const story = createStoryOverlay(initW, initH, disposables);
  const detectBallImpacts = createBallImpactDetector();

  let mainRig: RobotRig | null = null;
  let laneRigs: LaneRig[] = [];
  const mainTorso = new THREE.Vector3();

  const pointer = attachPointerTools({
    canvas,
    camera,
    controls,
    mujocoRoot: root,
    getFrame: () => frameRef.current,
    getRobot: () => live.current.robot,
    getTool: () => live.current.perturbTool,
    getCameraMode: () => live.current.cameraMode,
    onFireBall: (origin, target) => live.current.onFireBall(origin, target),
    onSpringTug: (target) => live.current.onSpringTug(target),
    onImpactMarker: shockwaves.trigger,
  });

  const resizeObserver =
    typeof ResizeObserver !== 'undefined'
      ? new ResizeObserver((entries) => {
          const entry = entries[0];
          if (!entry) return;
          const w = Math.max(1, Math.round(entry.contentRect.width));
          const h = Math.max(1, Math.round(entry.contentRect.height));
          renderer.setSize(w, h, false);
          cameraRig.resize(w, h);
          story.resize(w, h);
        })
      : null;
  resizeObserver?.observe(container);

  const updateFrameDriven = (frame: SimFrame3D, dt: number, t: number) => {
    const { robot: robotId, arenaActive: arenaOn, cameraMode: mode, creatorConfig: cfg } = live.current;
    const alpha = Math.max(0, Math.min(1, interpAlphaRef.current ?? 1));
    const prev = prevFrameRef.current;

    if (mainRig) {
      poseRobotRig(mainRig, prev, frame, alpha, dt, t, arenaOn ? mainTag.color : STUDIO_LED_COLOR, robotId, mainTorso);
    } else {
      mainTorso.set(frame.torsoPos[0], frame.torsoPos[1], frame.torsoPos[2]);
    }
    const interpPrev = canInterpolate(prev, frame) && alpha < 1 ? prev : null;

    // Arena side lanes (each simulates around y = 0; its group is shifted to the lane's y).
    const pack = poseLaneRigs(laneRigs, arenaOn ? arenaLanesRef.current : null, camera, alpha, dt, t, robotId);
    mainTag.update(arenaOn, mainTorso, camera);
    detectBallImpacts(frame.ballPositions, frame.torsoPos, shockwaves.trigger);

    const focusInput = {
      torso: mainTorso,
      packCenterX: (mainTorso.x + pack.sumX) / (1 + pack.count),
      arenaOn,
      robotId,
      mode,
      dt,
    };
    const focus = cameraRig.computeFocus(focusInput);
    env.follow(focus.rx, focus.rz);

    forceArrows.update(frame.contactForces, cfg.showForces);
    comSupport.update(frame, interpPrev, alpha, cfg.showComProjection);
    trail.update(frame, cfg.showTrails);
    tether.update(mainTorso, pointer.tugTarget());
    cameraRig.follow(focus, focusInput);
  };

  const update = (dt: number, t: number) => {
    controls.enabled = live.current.cameraMode === 'orbit' && !pointer.isDraggingTug();
    env.animate(t, live.current.arenaActive);
    const frame = frameRef.current;
    if (frame) updateFrameDriven(frame, dt, t);
    shockwaves.update(dt);
    story.update(storyRef.current, live.current.robot);
  };

  const render = () => {
    renderer.clear();
    renderer.render(scene, camera);
    story.render(renderer);
  };

  const api: StageApi = {
    renderNow: render,
    captureFramePng: () =>
      new Promise<Blob | null>((resolve) => {
        try {
          // preserveDrawingBuffer is off: draw synchronously, then read back in the same task.
          render();
          if (typeof canvas.toBlob !== 'function') {
            resolve(null);
            return;
          }
          canvas.toBlob((blob) => resolve(blob), 'image/png');
        } catch {
          resolve(null);
        }
      }),
  };

  return {
    api,
    update,
    render,
    triggerShockwave: shockwaves.trigger,
    setRobotGeoms(specs, robot) {
      if (mainRig) disposeRobotRig(mainRig);
      trail.reset();
      mainRig = createRobotRig(specs, robot, shared, { includeBalls: true });
      root.add(mainRig.group);
    },
    setArenaLanes(active, specs, robot) {
      disposeLaneRigs(laneRigs);
      laneRigs = active && specs.length > 0 ? createLaneRigs(specs, robot, shared, root) : [];
    },
    dispose() {
      resizeObserver?.disconnect();
      pointer.dispose();
      if (mainRig) disposeRobotRig(mainRig);
      mainRig = null;
      disposeLaneRigs(laneRigs);
      laneRigs = [];
      for (const d of disposables) d.dispose();
      controls.dispose();
      renderer.dispose();
    },
  };
}
