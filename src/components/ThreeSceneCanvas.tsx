import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  ROBOT_META_3D,
  type CameraMode3D,
  type CreatorConfig3D,
  type GeomVisualSpec,
  type PerturbTool3D,
  type RobotId3D,
  type SimFrame3D,
} from '../types/rl3d';
import { ALGO_ARENA_LANES, ARENA_MAIN_ALGORITHM, rankArenaLanes, type ArenaLaneView } from '../rl/algoArena';
import type { EvolutionStoryRuntime } from '../rl/evolutionStory';
import {
  MAX_HULL_VERTS,
  STORY_BANNER_HEIGHT,
  STORY_BANNER_WIDTH,
  buildGeomGeometry,
  buildGeomMaterial,
  computeConvexHull2D,
  createBlueprintFloorTexture,
  createContactShadowTexture,
  createDistanceLabelTexture,
  createNameTagTexture,
  drawStoryBanner,
  isBrightRgba,
  isPointInsideConvexPolygon,
  storyAccent,
} from './stage/sceneHelpers';
import { Camera, Crosshair, Flame, Hand, Orbit, Sparkles, Trophy, Video } from 'lucide-react';

/** Imperative stage handle: synchronous render + PNG capture with preserveDrawingBuffer disabled. */
export interface StageApi {
  captureFramePng: () => Promise<Blob | null>;
  renderNow: () => void;
}

export interface ThreeSceneCanvasProps {
  robot: RobotId3D;
  geomSpecs: GeomVisualSpec[];
  /** Latest physics frame (curr). */
  frameRef: RefObject<SimFrame3D | null>;
  /** Physics frame one control step before `frameRef` (prev) for render interpolation. */
  prevFrameRef: RefObject<SimFrame3D | null>;
  /** accumulator / CONTROL_DT in [0, 1]: blend factor between prev and curr. */
  interpAlphaRef: RefObject<number>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  iterationRef: RefObject<number>;
  stageApiRef: RefObject<StageApi | null>;
  /** Advances physics; called exactly once per animation frame right before renderer.render(). */
  onSimTick: (frameDtSeconds: number) => void;
  storyRef: RefObject<EvolutionStoryRuntime | null>;
  arenaActive: boolean;
  arenaLanesRef: RefObject<ArenaLaneView[] | null>;
  cameraMode: CameraMode3D;
  onCameraModeChange: (mode: CameraMode3D) => void;
  perturbTool: PerturbTool3D;
  onPerturbToolChange: (tool: PerturbTool3D) => void;
  creatorConfig: CreatorConfig3D;
  policyBadge: { label: string; tone: 'champion' | 'baseline' | 'milestone' | 'training' | 'story' | 'arena' };
  isTraining: boolean;
  shockwaveTrigger: number;
  onFireBall: (origin: [number, number, number], target: [number, number, number]) => void;
  onQuickFireBall: () => void;
  onSpringTug: (target: [number, number, number] | null) => void;
}

interface GeomMeshRecord {
  spec: GeomVisualSpec;
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial;
  glowColor: THREE.Color;
  glowIntensity: number;
}

/** One rendered robot (+ optional terrain copy) driven by a MuJoCo frame stream. */
interface RobotRig {
  group: THREE.Group;
  records: GeomMeshRecord[];
  ledMaterial: THREE.MeshStandardMaterial;
  shadowMaterial: THREE.MeshBasicMaterial;
  shadow: THREE.Mesh;
  owned: Array<{ dispose: () => void }>;
}

interface LaneRig {
  algorithm: ArenaLaneView['algorithm'];
  color: THREE.Color;
  rig: RobotRig;
  tag: THREE.Sprite | null;
}

interface ShockwaveSlot {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  active: boolean;
  age: number;
}

interface SharedRigAssets {
  knuckleGeo: THREE.SphereGeometry;
  knuckleMat: THREE.MeshStandardMaterial;
  shadowGeo: THREE.PlaneGeometry;
  shadowTex: THREE.Texture | null;
  /** Studio IBL applied per robot material (scene.environment would also light up the dark floor). */
  envMap: THREE.Texture | null;
}

const ROBOT_ENV_INTENSITY = 0.38;

const FORCE_POOL_SIZE = 16;
const TRAIL_MAX_POINTS = 240;
const SHOCKWAVE_POOL_SIZE = 6;
const SHOCKWAVE_DURATION = 0.58;
const HUD_INTERVAL_MS = 66;
const TELEPORT_SQ = 0.75 * 0.75;
const RUNWAY_LIGHTS_PER_SIDE = 44;
const MAX_PIXEL_RATIO = 1.5;

const POS_TORQUE_COLOR = new THREE.Color(0x22d3ee);
const NEG_TORQUE_COLOR = new THREE.Color(0xf43f5e);
const SUPPORT_SAFE_COLOR = new THREE.Color(0x10b981);
const SUPPORT_WARN_COLOR = new THREE.Color(0xf59e0b);
const LED_ALERT_COLOR = new THREE.Color(0xf43f5e);
const STUDIO_LED_COLOR = new THREE.Color(0x22d3ee);
const MAIN_LANE = ALGO_ARENA_LANES.find((l) => l.algorithm === ARENA_MAIN_ALGORITHM)!;
const SHADOW_FOOTPRINT: Record<RobotId3D, number> = { quadruped3d: 0.95, ant3d: 1.25, humanoid3d: 0.62 };

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;

/** True when prev -> curr is one continuous physics step chain (no reset / env swap in between). */
function canInterpolate(prev: SimFrame3D | null, curr: SimFrame3D): prev is SimFrame3D {
  return (
    prev !== null &&
    prev !== curr &&
    prev.geomPositions.length === curr.geomPositions.length &&
    prev.geomQuaternions.length === curr.geomQuaternions.length &&
    curr.step > prev.step &&
    curr.step - prev.step <= 4
  );
}

function setText(el: HTMLElement | null, text: string): void {
  if (el && el.textContent !== text) el.textContent = text;
}

interface HudEls {
  distance: HTMLSpanElement | null;
  speed: HTMLSpanElement | null;
  returnScore: HTMLSpanElement | null;
  iteration: HTMLSpanElement | null;
  status: HTMLSpanElement | null;
}

/** Writes the 4 telemetry readouts straight into the DOM (no React state, no re-render). */
function writeHud(els: HudEls, frame: SimFrame3D | null, iteration: number): void {
  setText(els.distance, `${(frame?.distance ?? 0).toFixed(2)} m`);
  setText(els.speed, `${Math.max(0, frame?.torsoVel[0] ?? 0).toFixed(2)} m/s`);
  setText(els.returnScore, (frame?.returnScore ?? 0).toFixed(1));
  setText(els.iteration, `#${iteration}`);
  setText(els.status, frame && !frame.alive ? 'Resetting…' : 'Stable');
}

interface LeaderboardRowEls {
  row: HTMLDivElement | null;
  label: HTMLSpanElement | null;
  distance: HTMLSpanElement | null;
}

function writeLeaderboard(
  rows: LeaderboardRowEls[],
  mainFrame: SimFrame3D | null,
  lanes: ArenaLaneView[] | null,
): void {
  const entries = ALGO_ARENA_LANES.map((lane) => {
    if (lane.algorithm === ARENA_MAIN_ALGORITHM) return { algorithm: lane.algorithm, distance: mainFrame?.distance ?? 0 };
    const view = lanes?.find((l) => l.algorithm === lane.algorithm);
    return { algorithm: lane.algorithm, distance: view?.frame?.distance ?? 0 };
  });
  const standings = rankArenaLanes(entries);
  const medals = ['1st', '2nd', '3rd'];
  standings.forEach((s, i) => {
    const r = rows[i];
    if (!r) return;
    setText(r.label, `${medals[i] ?? `${i + 1}th`}  ${s.label}`);
    setText(r.distance, `${s.distance.toFixed(2)} m`);
    if (r.row && r.row.style.color !== s.color) r.row.style.color = s.color;
  });
}

function createRobotRig(
  specs: GeomVisualSpec[],
  robot: RobotId3D,
  shared: SharedRigAssets,
  opts: { includeBalls: boolean; tint?: THREE.Color },
): RobotRig {
  const group = new THREE.Group();
  const records: GeomMeshRecord[] = [];
  const owned: Array<{ dispose: () => void }> = [];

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
      const r = Math.max(0.02, spec.size[0] * 1.24);
      knuckle.scale.setScalar(r);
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

  // Glowing status LED strip on the primary torso shell.
  if (primaryTorso) {
    const [sx, sy, sz] = primaryTorso.spec.size;
    const addLed = (geo: THREE.BufferGeometry, x: number, y: number, z: number) => {
      owned.push(geo);
      const led = new THREE.Mesh(geo, ledMaterial);
      led.position.set(x, y, z);
      primaryTorso!.mesh.add(led);
    };
    if (primaryTorso.spec.shape === 'box') {
      const strip = () => new THREE.BoxGeometry(sx * 1.55, 0.016, 0.008);
      addLed(strip(), 0, sy - 0.026, sz + 0.002);
      addLed(strip(), 0, -(sy - 0.026), sz + 0.002);
    } else if (primaryTorso.spec.shape === 'sphere') {
      const z = sx * 0.74;
      const ringR = Math.sqrt(Math.max(0, sx * sx - z * z)) + 0.004;
      addLed(new THREE.TorusGeometry(ringR, 0.009, 8, 40), 0, 0, z);
    } else {
      // Capsule chest: horizontal band across the front.
      addLed(new THREE.BoxGeometry(0.008, sx * 1.15, 0.016), sx + 0.002, 0, sy * 0.25);
    }
  }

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

function disposeRobotRig(rig: RobotRig): void {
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

/**
 * Poses every geom of `rig` at alpha between prev and curr (lerp positions, hemisphere-corrected slerp
 * rotations) and eases the torque glow. Writes the interpolated torso position into `outTorso`.
 */
function poseRobotRig(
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
  const torques = curr.actuatorTorques;
  const actions = curr.nnActions;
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

    if (rec.spec.actuatorIndex !== undefined) {
      const aIdx = rec.spec.actuatorIndex;
      const tq = aIdx < torques.length ? torques[aIdx] : 0;
      const actVal = aIdx < actions.length ? actions[aIdx] : 0;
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

const ASPECT_STAGE_CLASSES: Record<CreatorConfig3D['aspect'], string> = {
  studio: 'w-full min-h-[420px] sm:min-h-[500px] lg:min-h-[540px]',
  'reels-9-16': 'w-full max-w-[360px] aspect-[9/16] mx-auto',
  'youtube-16-9': 'w-full aspect-video',
  'square-1-1': 'w-full max-w-[540px] aspect-square mx-auto',
};

export function ThreeSceneCanvas({
  robot,
  geomSpecs,
  frameRef,
  prevFrameRef,
  interpAlphaRef,
  canvasRef,
  iterationRef,
  stageApiRef,
  onSimTick,
  storyRef,
  arenaActive,
  arenaLanesRef,
  cameraMode,
  onCameraModeChange,
  perturbTool,
  onPerturbToolChange,
  creatorConfig,
  policyBadge,
  isTraining,
  shockwaveTrigger,
  onFireBall,
  onQuickFireBall,
  onSpringTug,
}: ThreeSceneCanvasProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  // HUD readouts written imperatively from the render loop (~15 Hz)
  const hudDistanceRef = useRef<HTMLSpanElement | null>(null);
  const hudSpeedRef = useRef<HTMLSpanElement | null>(null);
  const hudReturnRef = useRef<HTMLSpanElement | null>(null);
  const hudIterationRef = useRef<HTMLSpanElement | null>(null);
  const hudStatusRef = useRef<HTMLSpanElement | null>(null);
  const leaderRowRefs = useRef<LeaderboardRowEls[]>(
    ALGO_ARENA_LANES.map(() => ({ row: null, label: null, distance: null })),
  );

  // Refs synced from latest props for zero-rebind RAF & pointer handlers
  const cameraModeRef = useRef<CameraMode3D>(cameraMode);
  const perturbToolRef = useRef<PerturbTool3D>(perturbTool);
  const creatorConfigRef = useRef<CreatorConfig3D>(creatorConfig);
  const robotRef = useRef<RobotId3D>(robot);
  const arenaActiveRef = useRef(arenaActive);
  const onFireBallRef = useRef(onFireBall);
  const onSpringTugRef = useRef(onSpringTug);
  const onSimTickRef = useRef(onSimTick);

  cameraModeRef.current = cameraMode;
  perturbToolRef.current = perturbTool;
  creatorConfigRef.current = creatorConfig;
  robotRef.current = robot;
  arenaActiveRef.current = arenaActive;
  onFireBallRef.current = onFireBall;
  onSpringTugRef.current = onSpringTug;
  onSimTickRef.current = onSimTick;

  const hudEls = (): HudEls => ({
    distance: hudDistanceRef.current,
    speed: hudSpeedRef.current,
    returnScore: hudReturnRef.current,
    iteration: hudIterationRef.current,
    status: hudStatusRef.current,
  });

  // Imperative handles into the Three.js scene
  const sceneBundleRef = useRef<{
    mujocoRoot: THREE.Group;
    shared: SharedRigAssets;
    mainRig: RobotRig | null;
    laneRigs: LaneRig[];
    triggerShockwave: (x: number, y: number) => void;
    resetTrail: () => void;
    tugTargetMj: [number, number, number] | null;
  } | null>(null);

  const prevShockTriggerRef = useRef(shockwaveTrigger);

  // Populate HUD readouts synchronously on mount so they are never empty.
  useLayoutEffect(() => {
    writeHud(hudEls(), frameRef.current, iterationRef.current ?? 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useLayoutEffect(() => {
    if (arenaActive) writeLeaderboard(leaderRowRefs.current, frameRef.current, arenaLanesRef.current);
  }, [arenaActive, frameRef, arenaLanesRef]);

  // Trigger visual shockwave whenever a ball is fired (button or canvas click)
  useEffect(() => {
    if (shockwaveTrigger === prevShockTriggerRef.current) return;
    prevShockTriggerRef.current = shockwaveTrigger;
    const bundle = sceneBundleRef.current;
    const f = frameRef.current;
    if (bundle && f) {
      bundle.triggerShockwave(f.torsoPos[0], f.torsoPos[1]);
    }
  }, [shockwaveTrigger, frameRef]);

  // Mount Three.js engine ONCE with single ResizeObserver + the ONE unified sim/render RAF loop
  useEffect(() => {
    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;

    let rafId = 0;
    let lastTs = performance.now();
    let lastHudTs = -Infinity;

    const tickSimAndHud = (ts: number): number => {
      const rawDt = Math.max(0, (ts - lastTs) / 1000);
      lastTs = ts;
      onSimTickRef.current(rawDt);
      if (ts - lastHudTs >= HUD_INTERVAL_MS) {
        lastHudTs = ts;
        writeHud(hudEls(), frameRef.current, iterationRef.current ?? 0);
        if (arenaActiveRef.current) writeLeaderboard(leaderRowRefs.current, frameRef.current, arenaLanesRef.current);
      }
      return Math.min(0.05, Math.max(0.001, rawDt));
    };

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: false,
        powerPreference: 'high-performance',
      });
    } catch {
      // Headless / no-WebGL: keep physics + HUD alive on the same single RAF loop.
      setWebglUnavailable(true);
      stageApiRef.current = {
        captureFramePng: () => Promise.resolve(null),
        renderNow: () => {},
      };
      const headlessLoop = (ts: number) => {
        rafId = requestAnimationFrame(headlessLoop);
        tickSimAndHud(ts);
      };
      rafId = requestAnimationFrame(headlessLoop);
      return () => {
        cancelAnimationFrame(rafId);
        stageApiRef.current = null;
      };
    }

    setWebglUnavailable(false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO));
    // Manual clears so the cinematic overlay can be composited on top inside the same frame.
    renderer.autoClear = false;

    const disposables: Array<{ dispose: () => void }> = [];

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#060913');
    scene.fog = new THREE.Fog('#060913', 14, 48);

    // Dim studio IBL so brushed titanium, carbon and chrome knuckles read as real PBR metals.
    // Skip expensive PMREM studio baking on CPU software WebGL (SwiftShader/llvmpipe) to keep CI fast.
    let robotEnvMap: THREE.Texture | null = null;
    try {
      const gl = renderer.getContext();
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const glRenderer = String(
        (dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : null) || gl.getParameter(gl.RENDERER) || '',
      );
      const isSoftwareRenderer = /swiftshader|llvmpipe|software/i.test(glRenderer);
      if (!isSoftwareRenderer) {
        const pmrem = new THREE.PMREMGenerator(renderer);
        const room = new RoomEnvironment();
        const envTex = pmrem.fromScene(room, 0.04).texture;
        room.traverse((o) => {
          const mesh = o as THREE.Mesh;
          mesh.geometry?.dispose();
          (mesh.material as THREE.Material | undefined)?.dispose?.();
        });
        pmrem.dispose();
        robotEnvMap = envTex;
        disposables.push(envTex);
      }
    } catch {
      // IBL is cosmetic; direct lights still render the scene.
    }

    const initW = Math.max(1, stage.clientWidth || 720);
    const initH = Math.max(1, stage.clientHeight || 480);
    renderer.setSize(initW, initH, false);

    const camera = new THREE.PerspectiveCamera(46, initW / initH, 0.08, 120);
    camera.position.set(-2.6, 1.85, 2.35);

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 1.1;
    controls.maxDistance = 16;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.target.set(0.4, 0.45, 0);
    controls.enabled = cameraModeRef.current === 'orbit';

    // 3-point robotics lab lighting
    const hemiLight = new THREE.HemisphereLight(0x7dd3fc, 0x0f172a, 1.05);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xf8fafc, 2.15);
    keyLight.position.set(4.5, 9.5, 6.0);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.left = -6;
    keyLight.shadow.camera.right = 6;
    keyLight.shadow.camera.top = 6;
    keyLight.shadow.camera.bottom = -6;
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 28;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.radius = 3;
    scene.add(keyLight);
    scene.add(keyLight.target);

    const rimLight = new THREE.DirectionalLight(0x818cf8, 1.05);
    rimLight.position.set(-5.5, 4.8, -5.2);
    scene.add(rimLight);
    scene.add(rimLight.target);

    const cyanFill = new THREE.DirectionalLight(0x22d3ee, 0.5);
    cyanFill.position.set(0, 3.0, -6.5);
    scene.add(cyanFill);

    // CRITICAL: Z-up -> Y-up MuJoCo Root Group
    const mujocoRoot = new THREE.Group();
    mujocoRoot.rotation.x = -Math.PI / 2;
    scene.add(mujocoRoot);

    // Obsidian studio lab floor with procedural blueprint grid
    const floorTex = createBlueprintFloorTexture();
    if (floorTex) disposables.push(floorTex);
    const floorGeo = new THREE.PlaneGeometry(160, 160);
    const floorMat = new THREE.MeshStandardMaterial({
      color: floorTex ? 0xffffff : 0x090e1c,
      map: floorTex ?? undefined,
      roughness: 0.36,
      metalness: 0.42,
    });
    disposables.push(floorGeo, floorMat);
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.receiveShadow = true;
    mujocoRoot.add(floorMesh);

    // 5m glowing cyan distance gates & strips along +X up to 40m
    const gateStripGeo = new THREE.BoxGeometry(0.08, 4.4, 0.012);
    const gateStripMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.72 });
    const pylonGeo = new THREE.CylinderGeometry(0.032, 0.042, 0.44, 12).rotateX(Math.PI / 2);
    const pylonMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      metalness: 0.75,
      roughness: 0.25,
      emissive: 0x06b6d4,
      emissiveIntensity: 0.85,
    });
    const labelGeo = new THREE.PlaneGeometry(0.75, 0.28);
    disposables.push(gateStripGeo, gateStripMat, pylonGeo, pylonMat, labelGeo);

    for (let m = 5; m <= 40; m += 5) {
      const strip = new THREE.Mesh(gateStripGeo, gateStripMat);
      strip.position.set(m, 0, 0.006);
      mujocoRoot.add(strip);

      const leftPylon = new THREE.Mesh(pylonGeo, pylonMat);
      leftPylon.position.set(m, 2.25, 0.22);
      mujocoRoot.add(leftPylon);

      const rightPylon = new THREE.Mesh(pylonGeo, pylonMat);
      rightPylon.position.set(m, -2.25, 0.22);
      mujocoRoot.add(rightPylon);

      const labelTex = createDistanceLabelTexture(m);
      if (labelTex) {
        const labelMat = new THREE.MeshBasicMaterial({
          map: labelTex,
          transparent: true,
          opacity: 0.9,
          depthWrite: false,
        });
        disposables.push(labelTex, labelMat);
        const labelMesh = new THREE.Mesh(labelGeo, labelMat);
        labelMesh.position.set(m + 0.46, -1.7, 0.01);
        mujocoRoot.add(labelMesh);
      }
    }

    // Center runway guide line along X
    const runwayGeo = new THREE.BoxGeometry(52, 0.03, 0.008);
    const runwayMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.24 });
    disposables.push(runwayGeo, runwayMat);
    const runwayLine = new THREE.Mesh(runwayGeo, runwayMat);
    runwayLine.position.set(22, 0, 0.004);
    mujocoRoot.add(runwayLine);

    // Luminous runway accent lights: one instanced draw call, a soft light wave chasing along +X
    const accentGeo = new THREE.BoxGeometry(0.16, 0.035, 0.012);
    const accentMat = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false });
    disposables.push(accentGeo, accentMat);
    const accentCount = RUNWAY_LIGHTS_PER_SIDE * 2;
    const accentLights = new THREE.InstancedMesh(accentGeo, accentMat, accentCount);
    const accentX = new Float32Array(accentCount);
    {
      const m4 = new THREE.Matrix4();
      for (let i = 0; i < accentCount; i++) {
        const x = 0.5 + (i % RUNWAY_LIGHTS_PER_SIDE);
        const y = i < RUNWAY_LIGHTS_PER_SIDE ? 2.62 : -2.62;
        accentX[i] = x;
        m4.makeTranslation(x, y, 0.007);
        accentLights.setMatrixAt(i, m4);
        accentLights.setColorAt(i, POS_TORQUE_COLOR);
      }
    }
    accentLights.frustumCulled = false;
    mujocoRoot.add(accentLights);
    const accentColor = new THREE.Color();
    const accentBase = new THREE.Color(0x0e7490);

    // Arena lane strips (Cyan ARS / Emerald Sep-CMA-ES / Amber OpenAI ES)
    const laneStripGeo = new THREE.BoxGeometry(60, 0.05, 0.006);
    disposables.push(laneStripGeo);
    const laneStrips: THREE.Mesh[] = ALGO_ARENA_LANES.map((lane) => {
      const mat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(lane.color),
        transparent: true,
        opacity: 0.55,
        toneMapped: false,
        depthWrite: false,
      });
      disposables.push(mat);
      const strip = new THREE.Mesh(laneStripGeo, mat);
      strip.position.set(28, lane.laneY, 0.005);
      strip.visible = false;
      mujocoRoot.add(strip);
      return strip;
    });

    // Shared rig assets (knuckles + contact disc)
    const shared: SharedRigAssets = {
      knuckleGeo: new THREE.SphereGeometry(1, 18, 14),
      knuckleMat: new THREE.MeshStandardMaterial({
        color: 0xd5dce6,
        metalness: 0.9,
        roughness: 0.2,
        envMap: robotEnvMap,
        envMapIntensity: ROBOT_ENV_INTENSITY * 1.4,
      }),
      shadowGeo: new THREE.PlaneGeometry(1, 1),
      shadowTex: createContactShadowTexture(),
      envMap: robotEnvMap,
    };
    disposables.push(shared.knuckleGeo, shared.knuckleMat, shared.shadowGeo);
    if (shared.shadowTex) disposables.push(shared.shadowTex);

    // Main lane "Sep-CMA-ES" floating tag (Arena only)
    const mainTagTex = createNameTagTexture(MAIN_LANE.label, MAIN_LANE.color);
    const mainTagMat = new THREE.SpriteMaterial({ map: mainTagTex ?? undefined, transparent: true, depthWrite: false });
    if (mainTagTex) disposables.push(mainTagTex);
    disposables.push(mainTagMat);
    const mainTag = new THREE.Sprite(mainTagMat);
    mainTag.scale.set(0.84, 0.21, 1);
    mainTag.visible = false;
    mujocoRoot.add(mainTag);
    const mainLaneColor = new THREE.Color(MAIN_LANE.color);

    // --- PhD 3D Overlays (ALL pooled / zero per-frame allocations) ---

    // 1) GRF ArrowHelper pool (16 vectors)
    const forceArrows: THREE.ArrowHelper[] = [];
    const defaultDir = new THREE.Vector3(0, 0, 1);
    const defaultOrigin = new THREE.Vector3(0, 0, 0);
    for (let i = 0; i < FORCE_POOL_SIZE; i++) {
      const arrow = new THREE.ArrowHelper(defaultDir, defaultOrigin, 0.5, 0x34d399, 0.14, 0.08);
      arrow.visible = false;
      mujocoRoot.add(arrow);
      forceArrows.push(arrow);
    }

    // 2) CoM Plumb Line + Floor Reticle + Support Polygon
    const plumbPositions = new Float32Array(6);
    const plumbGeo = new THREE.BufferGeometry();
    plumbGeo.setAttribute('position', new THREE.BufferAttribute(plumbPositions, 3));
    const plumbMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9 });
    disposables.push(plumbGeo, plumbMat);
    const plumbLine = new THREE.Line(plumbGeo, plumbMat);
    plumbLine.frustumCulled = false;
    plumbLine.visible = false;
    mujocoRoot.add(plumbLine);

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
    mujocoRoot.add(reticleMesh);
    const comDotMesh = new THREE.Mesh(comDotGeo, comDotMat);
    comDotMesh.visible = false;
    mujocoRoot.add(comDotMesh);

    const supportFillPositions = new Float32Array(MAX_HULL_VERTS * 3 * 3);
    const supportFillGeo = new THREE.BufferGeometry();
    supportFillGeo.setAttribute('position', new THREE.BufferAttribute(supportFillPositions, 3));
    supportFillGeo.setDrawRange(0, 0);
    const supportFillMat = new THREE.MeshBasicMaterial({
      color: SUPPORT_SAFE_COLOR,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    });
    const supportEdgePositions = new Float32Array((MAX_HULL_VERTS + 1) * 3);
    const supportEdgeGeo = new THREE.BufferGeometry();
    supportEdgeGeo.setAttribute('position', new THREE.BufferAttribute(supportEdgePositions, 3));
    supportEdgeGeo.setDrawRange(0, 0);
    const supportEdgeMat = new THREE.LineBasicMaterial({
      color: SUPPORT_SAFE_COLOR,
      transparent: true,
      opacity: 0.92,
    });
    disposables.push(supportFillGeo, supportFillMat, supportEdgeGeo, supportEdgeMat);
    const supportFillMesh = new THREE.Mesh(supportFillGeo, supportFillMat);
    supportFillMesh.frustumCulled = false;
    supportFillMesh.visible = false;
    mujocoRoot.add(supportFillMesh);
    const supportEdgeLine = new THREE.Line(supportEdgeGeo, supportEdgeMat);
    supportEdgeLine.frustumCulled = false;
    supportEdgeLine.visible = false;
    mujocoRoot.add(supportEdgeLine);

    // 3) 240-point ring-buffer CoM Trail
    const trailRingX = new Float32Array(TRAIL_MAX_POINTS);
    const trailRingY = new Float32Array(TRAIL_MAX_POINTS);
    const trailRingZ = new Float32Array(TRAIL_MAX_POINTS);
    let trailHead = 0;
    let trailCount = 0;
    let lastTrailStep = -1;
    let lastTrailX = 0;

    const trailPositions = new Float32Array(TRAIL_MAX_POINTS * 3);
    const trailGeo = new THREE.BufferGeometry();
    trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
    trailGeo.setDrawRange(0, 0);
    const trailMat = new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.85 });
    disposables.push(trailGeo, trailMat);
    const trailLine = new THREE.Line(trailGeo, trailMat);
    trailLine.frustumCulled = false;
    mujocoRoot.add(trailLine);

    const resetTrail = () => {
      trailHead = 0;
      trailCount = 0;
      lastTrailStep = -1;
      trailGeo.setDrawRange(0, 0);
    };

    // 4) Impact Shockwaves Pool
    const shockGeo = new THREE.RingGeometry(0.12, 0.2, 32);
    disposables.push(shockGeo);
    const shockwaves: ShockwaveSlot[] = [];
    let shockNext = 0;
    for (let i = 0; i < SHOCKWAVE_POOL_SIZE; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0xf97316,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      disposables.push(mat);
      const mesh = new THREE.Mesh(shockGeo, mat);
      mesh.visible = false;
      mujocoRoot.add(mesh);
      shockwaves.push({ mesh, material: mat, active: false, age: 0 });
    }

    const triggerShockwave = (x: number, y: number) => {
      const slot = shockwaves[shockNext];
      shockNext = (shockNext + 1) % SHOCKWAVE_POOL_SIZE;
      slot.active = true;
      slot.age = 0;
      slot.mesh.position.set(x, y, 0.018);
      slot.mesh.scale.set(1, 1, 1);
      slot.material.opacity = 0.92;
      slot.mesh.visible = true;
    };

    // 5) 3D Spring Tug Laser + Orb
    const tugPositions = new Float32Array(6);
    const tugGeo = new THREE.BufferGeometry();
    tugGeo.setAttribute('position', new THREE.BufferAttribute(tugPositions, 3));
    const tugMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.95 });
    const tugOrbGeo = new THREE.SphereGeometry(0.085, 16, 12);
    const tugOrbMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.9 });
    disposables.push(tugGeo, tugMat, tugOrbGeo, tugOrbMat);
    const tugLine = new THREE.Line(tugGeo, tugMat);
    tugLine.frustumCulled = false;
    tugLine.visible = false;
    mujocoRoot.add(tugLine);
    const tugOrb = new THREE.Mesh(tugOrbGeo, tugOrbMat);
    tugOrb.visible = false;
    mujocoRoot.add(tugOrb);

    // 6) Burned-in cinematic overlay (Evolution Story banner + chapter progress strip)
    const overlayScene = new THREE.Scene();
    const overlayCam = new THREE.OrthographicCamera(0, initW, initH, 0, -10, 10);
    const bannerCanvas = document.createElement('canvas');
    bannerCanvas.width = STORY_BANNER_WIDTH;
    bannerCanvas.height = STORY_BANNER_HEIGHT;
    const bannerCtx = bannerCanvas.getContext('2d');
    const bannerTex = new THREE.CanvasTexture(bannerCanvas);
    bannerTex.colorSpace = THREE.SRGBColorSpace;
    const overlayPlane = new THREE.PlaneGeometry(1, 1);
    const bannerMat = new THREE.MeshBasicMaterial({
      map: bannerTex,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });
    const segBgMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.16,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });
    disposables.push(bannerTex, overlayPlane, bannerMat, segBgMat);
    const bannerMesh = new THREE.Mesh(overlayPlane, bannerMat);
    overlayScene.add(bannerMesh);
    const segBgs: THREE.Mesh[] = [];
    const segFills: Array<{ mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial }> = [];
    for (let i = 0; i < 4; i++) {
      const bg = new THREE.Mesh(overlayPlane, segBgMat);
      overlayScene.add(bg);
      segBgs.push(bg);
      const mat = new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, depthWrite: false, toneMapped: false });
      disposables.push(mat);
      const fill = new THREE.Mesh(overlayPlane, mat);
      fill.renderOrder = 2;
      overlayScene.add(fill);
      segFills.push({ mesh: fill, mat });
    }
    const overlayLayout = { segLeft: [0, 0, 0, 0], segW: 0, segY: 0, segH: 6 };
    const layoutOverlay = (w: number, h: number) => {
      overlayCam.left = 0;
      overlayCam.right = w;
      overlayCam.top = h;
      overlayCam.bottom = 0;
      overlayCam.updateProjectionMatrix();
      const bw = Math.min(w * 0.92, 640);
      const bh = bw * (STORY_BANNER_HEIGHT / STORY_BANNER_WIDTH);
      const topInset = w < 480 ? 112 : 76;
      const by = h - topInset - bh / 2;
      bannerMesh.scale.set(bw, bh, 1);
      bannerMesh.position.set(w / 2, by, 0);
      const gap = 6;
      const segW = (bw - gap * 3) / 4;
      const segH = Math.max(5, Math.round(bh * 0.05));
      const segY = by - bh / 2 - 8 - segH / 2;
      const left = w / 2 - bw / 2;
      for (let i = 0; i < 4; i++) {
        const x0 = left + i * (segW + gap);
        overlayLayout.segLeft[i] = x0;
        segBgs[i].scale.set(segW, segH, 1);
        segBgs[i].position.set(x0 + segW / 2, segY, 0);
      }
      overlayLayout.segW = segW;
      overlayLayout.segY = segY;
      overlayLayout.segH = segH;
    };
    layoutOverlay(initW, initH);
    let bannerStages: EvolutionStoryRuntime['stages'] | null = null;
    let bannerIndex = -1;
    let bannerRobot: RobotId3D | null = null;
    let overlayVisible = false;

    const bundle = {
      mujocoRoot,
      shared,
      mainRig: null as RobotRig | null,
      laneRigs: [] as LaneRig[],
      triggerShockwave,
      resetTrail,
      tugTargetMj: null as [number, number, number] | null,
    };
    sceneBundleRef.current = bundle;

    // Scratch buffers (zero per-frame allocations)
    const scratchVecA = new THREE.Vector3();
    const scratchDesiredCam = new THREE.Vector3();
    const scratchDesiredTarget = new THREE.Vector3();
    const scratchCamTarget = new THREE.Vector3(0.4, 0.45, 0);
    const scratchRaycaster = new THREE.Raycaster();
    const scratchNdc = new THREE.Vector2();
    const scratchPlane = new THREE.Plane();
    const scratchHitWorld = new THREE.Vector3();
    const scratchHitLocal = new THREE.Vector3();
    const scratchCamLocal = new THREE.Vector3();
    const scratchTorsoWorld = new THREE.Vector3();
    const scratchCamDir = new THREE.Vector3();
    const mainTorso = new THREE.Vector3();
    const laneTorso = new THREE.Vector3();

    const footX = new Float32Array(16);
    const footY = new Float32Array(16);
    const idxScratch = new Int32Array(16);
    const lowerScratch = new Int32Array(16);
    const upperScratch = new Int32Array(16);
    const hullX = new Float32Array(MAX_HULL_VERTS);
    const hullY = new Float32Array(MAX_HULL_VERTS);

    const prevBallNearTorso = new Uint8Array(8);
    let prevTorsoWorldX = 0;
    let prevTorsoWorldZ = 0;
    let hasPrevTorso = false;
    let resetGlide = 0;
    let orbitShiftX = 0;
    let orbitShiftZ = 0;
    let arenaFocusX = 0;

    const raycastToTorsoPlaneMj = (clientX: number, clientY: number): [number, number, number] | null => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      scratchNdc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
      scratchRaycaster.setFromCamera(scratchNdc, camera);

      const f = frameRef.current;
      const nomZ = ROBOT_META_3D[robotRef.current].nominalTorsoZ;
      if (f) {
        scratchTorsoWorld.set(f.torsoPos[0], f.torsoPos[1], f.torsoPos[2]);
      } else {
        scratchTorsoWorld.set(0, 0, nomZ);
      }
      mujocoRoot.localToWorld(scratchTorsoWorld);

      camera.getWorldDirection(scratchCamDir);
      scratchPlane.setFromNormalAndCoplanarPoint(scratchCamDir, scratchTorsoWorld);
      if (!scratchRaycaster.ray.intersectPlane(scratchPlane, scratchHitWorld)) return null;

      scratchHitLocal.copy(scratchHitWorld);
      mujocoRoot.worldToLocal(scratchHitLocal);
      return [scratchHitLocal.x, scratchHitLocal.y, scratchHitLocal.z];
    };

    // Interactive pointer controls: Cannon click vs Orbit drag & Spring Tug drag
    let pointerDownPos: { x: number; y: number; id: number } | null = null;
    let draggingTug = false;

    const handlePointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      pointerDownPos = { x: e.clientX, y: e.clientY, id: e.pointerId };

      if (perturbToolRef.current === 'tug') {
        draggingTug = true;
        controls.enabled = false;
        try {
          canvas.setPointerCapture(e.pointerId);
        } catch {
          // Ignore capture errors in synthetic test events
        }
        const hit = raycastToTorsoPlaneMj(e.clientX, e.clientY);
        if (hit) {
          const clamped: [number, number, number] = [hit[0], hit[1], Math.max(0.25, hit[2])];
          bundle.tugTargetMj = clamped;
          onSpringTugRef.current(clamped);
        }
      }
    };

    const handlePointerMove = (e: PointerEvent) => {
      if (!draggingTug) return;
      const hit = raycastToTorsoPlaneMj(e.clientX, e.clientY);
      if (hit) {
        const clamped: [number, number, number] = [hit[0], hit[1], Math.max(0.25, hit[2])];
        bundle.tugTargetMj = clamped;
        onSpringTugRef.current(clamped);
      }
    };

    const endTug = (e: PointerEvent) => {
      if (draggingTug) {
        draggingTug = false;
        bundle.tugTargetMj = null;
        onSpringTugRef.current(null);
        controls.enabled = cameraModeRef.current === 'orbit';
        try {
          if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
        } catch {
          // Ignore
        }
      }
    };

    const handlePointerUp = (e: PointerEvent) => {
      if (draggingTug) {
        endTug(e);
        pointerDownPos = null;
        return;
      }

      if (perturbToolRef.current === 'cannon' && pointerDownPos && pointerDownPos.id === e.pointerId) {
        const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
        if (dist < 6) {
          const targetMj = raycastToTorsoPlaneMj(e.clientX, e.clientY);
          if (targetMj) {
            scratchCamLocal.copy(camera.position);
            mujocoRoot.worldToLocal(scratchCamLocal);

            const dx = scratchCamLocal.x - targetMj[0];
            const dy = scratchCamLocal.y - targetMj[1];
            const dz = scratchCamLocal.z - targetMj[2];
            const len = Math.hypot(dx, dy, dz) || 1;
            const originMj: [number, number, number] = [
              targetMj[0] + (dx / len) * 2.8,
              targetMj[1] + (dy / len) * 2.8,
              Math.max(0.45, targetMj[2] + (dz / len) * 2.8),
            ];
            onFireBallRef.current(originMj, targetMj);
            triggerShockwave(targetMj[0], targetMj[1]);
          }
        }
      }
      pointerDownPos = null;
    };

    const handlePointerCancel = (e: PointerEvent) => {
      endTug(e);
      pointerDownPos = null;
    };

    canvas.addEventListener('pointerdown', handlePointerDown);
    canvas.addEventListener('pointermove', handlePointerMove);
    canvas.addEventListener('pointerup', handlePointerUp);
    canvas.addEventListener('pointercancel', handlePointerCancel);

    // Single ResizeObserver mounted once
    const resizeObserver =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver((entries) => {
            const entry = entries[0];
            if (!entry) return;
            const w = Math.max(1, Math.round(entry.contentRect.width));
            const h = Math.max(1, Math.round(entry.contentRect.height));
            renderer.setSize(w, h, false);
            camera.aspect = w / h;
            camera.updateProjectionMatrix();
            layoutOverlay(w, h);
          })
        : null;
    resizeObserver?.observe(stage);

    /** Advances every visual (interpolated poses, overlays, camera) by `dt` seconds. */
    const updateScene = (dt: number, t: number) => {
      const frame = frameRef.current;
      const cfg = creatorConfigRef.current;
      const mode = cameraModeRef.current;
      const robotId = robotRef.current;
      const arenaOn = arenaActiveRef.current;
      const alpha = Math.max(0, Math.min(1, interpAlphaRef.current ?? 1));

      controls.enabled = mode === 'orbit' && !draggingTug;

      // Chasing runway light wave
      for (let i = 0; i < accentCount; i++) {
        const wave = Math.max(0, Math.sin(accentX[i] * 0.55 - t * 3.2));
        const k = 0.25 + 0.75 * wave * wave * wave * wave;
        accentColor.copy(accentBase).lerp(POS_TORQUE_COLOR, k);
        accentLights.setColorAt(i, accentColor);
      }
      if (accentLights.instanceColor) accentLights.instanceColor.needsUpdate = true;

      for (const strip of laneStrips) strip.visible = arenaOn;

      if (frame) {
        const prev = prevFrameRef.current;
        const mainRig = bundle.mainRig;
        if (mainRig) {
          poseRobotRig(mainRig, prev, frame, alpha, dt, t, arenaOn ? mainLaneColor : STUDIO_LED_COLOR, robotId, mainTorso);
        } else {
          mainTorso.set(frame.torsoPos[0], frame.torsoPos[1], frame.torsoPos[2]);
        }
        const interp = canInterpolate(prev, frame) && alpha < 1;

        // Arena side lanes (each lane simulates around y = 0; its group is shifted to laneY)
        const applyTagScale = (tag: THREE.Sprite, mjX: number, mjY: number, mjZ: number) => {
          scratchTorsoWorld.set(mjX, mjZ, -mjY);
          const dist = Math.min(14, Math.max(0.8, camera.position.distanceTo(scratchTorsoWorld)));
          const h = 0.044 * dist;
          tag.scale.set(h * 4, h, 1);
        };

        let focusSum = mainTorso.x;
        let focusN = 1;
        const laneViews = arenaOn ? arenaLanesRef.current : null;
        for (const lr of bundle.laneRigs) {
          const view = laneViews?.find((v) => v.algorithm === lr.algorithm) ?? null;
          if (!view || !view.frame) {
            lr.rig.group.visible = false;
            if (lr.tag) lr.tag.visible = false;
            continue;
          }
          lr.rig.group.visible = true;
          poseRobotRig(lr.rig, view.prevFrame, view.frame, alpha, dt, t, lr.color, robotId, laneTorso);
          if (lr.tag) {
            lr.tag.visible = true;
            lr.tag.position.set(laneTorso.x, laneTorso.y, laneTorso.z + 0.62);
            applyTagScale(lr.tag, laneTorso.x, lr.rig.group.position.y + laneTorso.y, laneTorso.z + 0.62);
          }
          focusSum += laneTorso.x;
          focusN += 1;
        }
        mainTag.visible = arenaOn;
        if (arenaOn) {
          mainTag.position.set(mainTorso.x, mainTorso.y, mainTorso.z + 0.62);
          applyTagScale(mainTag, mainTorso.x, mainTorso.y, mainTorso.z + 0.62);
        }

        // Detect ball impacts near robot torso to spawn shockwave
        const balls = frame.ballPositions;
        for (let b = 0; b < balls.length && b < prevBallNearTorso.length; b++) {
          const bp = balls[b];
          const active = bp[2] > -0.8;
          const near =
            active &&
            Math.hypot(bp[0] - frame.torsoPos[0], bp[1] - frame.torsoPos[1], bp[2] - frame.torsoPos[2]) < 0.55;
          if (near && !prevBallNearTorso[b]) {
            triggerShockwave(bp[0], bp[1]);
          }
          prevBallNearTorso[b] = near ? 1 : 0;
        }

        // Camera focus: the robot, or the pack centre in the Arena
        if (arenaOn) {
          const focusTarget = focusSum / focusN;
          arenaFocusX += (focusTarget - arenaFocusX) * (1 - Math.exp(-4 * dt));
          if (Math.abs(focusTarget - arenaFocusX) > 6) arenaFocusX = focusTarget;
        } else {
          arenaFocusX = mainTorso.x;
        }
        const rx = arenaOn ? arenaFocusX : mainTorso.x;
        const ry = arenaOn ? ROBOT_META_3D[robotId].nominalTorsoZ : mainTorso.z; // Three.js Y = MuJoCo Z
        const rz = arenaOn ? 0 : -mainTorso.y; // Three.js Z = -MuJoCo Y

        // Keep floor tiled seamlessly & shadow key light centered on robot X
        floorMesh.position.x = Math.floor(rx / 4) * 4;
        keyLight.position.set(rx + 4.5, 9.5, rz + 6.0);
        keyLight.target.position.set(rx, 0.4, rz);
        keyLight.target.updateMatrixWorld();
        rimLight.position.set(rx - 5.5, 4.8, rz - 5.2);
        rimLight.target.position.set(rx, 0.5, rz);
        rimLight.target.updateMatrixWorld();

        // 2) GRF ArrowHelper overlay
        const contacts = frame.contactForces;
        const showForces = cfg.showForces;
        for (let i = 0; i < FORCE_POOL_SIZE; i++) {
          const arrow = forceArrows[i];
          if (showForces && i < contacts.length && contacts[i].magnitude > 0.5) {
            const c = contacts[i];
            scratchVecA.set(c.force[0], c.force[1], c.force[2]);
            const mag = scratchVecA.length();
            if (mag > 1e-4) {
              scratchVecA.divideScalar(mag);
              arrow.position.set(c.pos[0], c.pos[1], c.pos[2]);
              arrow.setDirection(scratchVecA);
              const len = Math.min(1.35, Math.max(0.16, mag * 0.0085));
              arrow.setLength(len, Math.min(0.22, len * 0.28), Math.min(0.11, len * 0.16));
              arrow.visible = true;
            } else {
              arrow.visible = false;
            }
          } else {
            arrow.visible = false;
          }
        }

        // 3) CoM Plumb Line + Reticle + Dynamic Support Polygon
        if (cfg.showComProjection) {
          const pc = interp ? prev!.comPos : frame.comPos;
          const cx = lerp(pc[0], frame.comPos[0], interp ? alpha : 1);
          const cy = lerp(pc[1], frame.comPos[1], interp ? alpha : 1);
          const cz = lerp(pc[2], frame.comPos[2], interp ? alpha : 1);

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
          for (let i = 0; i < feet.length && fCount < 16; i++) {
            if (feet[i][2] < 0.14) {
              footX[fCount] = feet[i][0];
              footY[fCount] = feet[i][1];
              fCount++;
            }
          }

          const hCount = computeConvexHull2D(
            footX,
            footY,
            fCount,
            idxScratch,
            lowerScratch,
            upperScratch,
            hullX,
            hullY,
          );
          const inside = isPointInsideConvexPolygon(cx, cy, hullX, hullY, hCount);
          const polyColor = inside ? SUPPORT_SAFE_COLOR : SUPPORT_WARN_COLOR;
          supportFillMat.color.copy(polyColor);
          supportEdgeMat.color.copy(polyColor);
          reticleMat.color.copy(polyColor);

          if (hCount >= 3) {
            let vIdx = 0;
            for (let i = 1; i < hCount - 1; i++) {
              supportFillPositions[vIdx++] = hullX[0];
              supportFillPositions[vIdx++] = hullY[0];
              supportFillPositions[vIdx++] = 0.013;

              supportFillPositions[vIdx++] = hullX[i];
              supportFillPositions[vIdx++] = hullY[i];
              supportFillPositions[vIdx++] = 0.013;

              supportFillPositions[vIdx++] = hullX[i + 1];
              supportFillPositions[vIdx++] = hullY[i + 1];
              supportFillPositions[vIdx++] = 0.013;
            }
            supportFillGeo.setDrawRange(0, (hCount - 2) * 3);
            (supportFillGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
            supportFillMesh.visible = true;
          } else {
            supportFillMesh.visible = false;
          }

          if (hCount >= 2) {
            let eIdx = 0;
            for (let i = 0; i < hCount; i++) {
              supportEdgePositions[eIdx++] = hullX[i];
              supportEdgePositions[eIdx++] = hullY[i];
              supportEdgePositions[eIdx++] = 0.016;
            }
            supportEdgePositions[eIdx++] = hullX[0];
            supportEdgePositions[eIdx++] = hullY[0];
            supportEdgePositions[eIdx++] = 0.016;
            supportEdgeGeo.setDrawRange(0, hCount + 1);
            (supportEdgeGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
            supportEdgeLine.visible = true;
          } else {
            supportEdgeLine.visible = false;
          }
        } else {
          plumbLine.visible = false;
          reticleMesh.visible = false;
          comDotMesh.visible = false;
          supportFillMesh.visible = false;
          supportEdgeLine.visible = false;
        }

        // 4) 240-point CoM Trail Ring Buffer
        if (frame.step <= 1 || Math.abs(frame.comPos[0] - lastTrailX) > 1.8) {
          trailHead = 0;
          trailCount = 0;
          lastTrailStep = -1;
        }
        if (frame.step !== lastTrailStep) {
          lastTrailStep = frame.step;
          lastTrailX = frame.comPos[0];
          trailRingX[trailHead] = frame.comPos[0];
          trailRingY[trailHead] = frame.comPos[1];
          trailRingZ[trailHead] = frame.comPos[2];
          trailHead = (trailHead + 1) % TRAIL_MAX_POINTS;
          if (trailCount < TRAIL_MAX_POINTS) trailCount++;
        }
        if (cfg.showTrails && trailCount >= 2) {
          const start = trailCount === TRAIL_MAX_POINTS ? trailHead : 0;
          for (let i = 0; i < trailCount; i++) {
            const idx = (start + i) % TRAIL_MAX_POINTS;
            trailPositions[i * 3] = trailRingX[idx];
            trailPositions[i * 3 + 1] = trailRingY[idx];
            trailPositions[i * 3 + 2] = trailRingZ[idx];
          }
          trailGeo.setDrawRange(0, trailCount);
          (trailGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          trailLine.visible = true;
        } else {
          trailLine.visible = false;
        }

        // 5) Spring Tug Laser
        if (bundle.tugTargetMj) {
          const tt = bundle.tugTargetMj;
          tugPositions[0] = mainTorso.x;
          tugPositions[1] = mainTorso.y;
          tugPositions[2] = mainTorso.z;
          tugPositions[3] = tt[0];
          tugPositions[4] = tt[1];
          tugPositions[5] = tt[2];
          (tugGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
          tugLine.visible = true;
          tugOrb.position.set(tt[0], tt[1], tt[2]);
          tugOrb.visible = true;
        } else {
          tugLine.visible = false;
          tugOrb.visible = false;
        }

        // 6) Smooth Camera Tracking with damped glide-back on episode resets (never a hard snap)
        if (hasPrevTorso && rx - prevTorsoWorldX < -0.8) resetGlide = 0.9;
        resetGlide = Math.max(0, resetGlide - dt);
        const isTall = robotId === 'humanoid3d';
        const heightBias = isTall ? 0.38 : 0.0;
        const followRate = resetGlide > 0 ? 3.2 : 6.5;
        const camAlpha = 1 - Math.exp(-followRate * dt);

        if (mode === 'orbit') {
          if (hasPrevTorso) {
            const dx = rx - prevTorsoWorldX;
            const dz = rz - prevTorsoWorldZ;
            if (Math.abs(dx) < 2.5 && Math.abs(dz) < 2.5) {
              controls.target.x += dx;
              controls.target.z += dz;
              camera.position.x += dx;
              camera.position.z += dz;
            } else {
              // Teleport: queue the jump and glide the rig there over ~1 s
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
        } else {
          orbitShiftX = 0;
          orbitShiftZ = 0;
          if (arenaOn) {
            if (mode === 'chase') {
              scratchDesiredCam.set(rx - 3.4, 3.1 + heightBias, 5.6);
              scratchDesiredTarget.set(rx + 1.0, 0.35, 0);
            } else if (mode === 'hero') {
              scratchDesiredCam.set(rx + 3.4, 2.6 + heightBias, 5.2);
              scratchDesiredTarget.set(rx + 0.2, 0.35, 0);
            } else {
              scratchDesiredCam.set(rx + 0.4, 2.2 + heightBias, 6.6);
              scratchDesiredTarget.set(rx + 0.4, 0.35, 0);
            }
          } else if (mode === 'chase') {
            scratchDesiredCam.set(rx - 2.65, Math.max(1.2, ry + 1.15 + heightBias), rz + 2.25);
            scratchDesiredTarget.set(rx + 0.65, Math.max(0.32, ry * 0.75 + 0.1), rz);
          } else if (mode === 'hero') {
            scratchDesiredCam.set(rx + 2.45, Math.max(1.05, ry + 0.85 + heightBias), rz + 2.35);
            scratchDesiredTarget.set(rx + 0.15, Math.max(0.32, ry * 0.75 + 0.08), rz);
          } else {
            // side profile
            scratchDesiredCam.set(rx + 0.35, Math.max(0.95, ry + 0.55 + heightBias), rz + 3.45);
            scratchDesiredTarget.set(rx + 0.35, Math.max(0.32, ry * 0.75 + 0.08), rz);
          }
          camera.position.lerp(scratchDesiredCam, camAlpha);
          scratchCamTarget.lerp(scratchDesiredTarget, camAlpha);
          camera.lookAt(scratchCamTarget);
          controls.target.copy(scratchCamTarget);
        }

        prevTorsoWorldX = rx;
        prevTorsoWorldZ = rz;
        hasPrevTorso = true;
      }

      // Animate pooled shockwaves
      for (let i = 0; i < SHOCKWAVE_POOL_SIZE; i++) {
        const s = shockwaves[i];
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

      // Evolution Story banner + progress strip
      const story = storyRef.current;
      overlayVisible = !!story && story.stages.length > 0;
      if (story && overlayVisible) {
        const idx = Math.max(0, Math.min(story.stages.length - 1, story.index));
        if (story.stages !== bannerStages || idx !== bannerIndex || robotId !== bannerRobot) {
          bannerStages = story.stages;
          bannerIndex = idx;
          bannerRobot = robotId;
          if (bannerCtx) {
            drawStoryBanner(bannerCtx, story.stages[idx], idx, story.stages.length, ROBOT_META_3D[robotId].name);
            bannerTex.needsUpdate = true;
          }
        }
        const { segLeft, segW, segY, segH } = overlayLayout;
        for (let i = 0; i < segFills.length; i++) {
          const st = story.stages[i];
          const fill =
            i < idx ? 1 : i === idx && st ? Math.max(0, Math.min(1, story.elapsed / st.durationSec)) : 0;
          const seg = segFills[i];
          seg.mesh.visible = fill > 0.001 && !!st;
          if (!st) continue;
          seg.mat.color.set(storyAccent(st.key));
          const fw = Math.max(0.5, segW * fill);
          seg.mesh.scale.set(fw, segH, 1);
          seg.mesh.position.set(segLeft[i] + fw / 2, segY, 0);
        }
      }
    };

    const drawFrame = () => {
      renderer.clear();
      renderer.render(scene, camera);
      if (overlayVisible) {
        renderer.clearDepth();
        renderer.render(overlayScene, overlayCam);
      }
    };

    // ONE unified loop: physics step -> HUD DOM write (~15 Hz) -> interpolated scene update -> render
    const animate = (ts: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = tickSimAndHud(ts);
      updateScene(dt, ts / 1000);
      drawFrame();
    };
    rafId = requestAnimationFrame(animate);

    stageApiRef.current = {
      renderNow: drawFrame,
      captureFramePng: () =>
        new Promise<Blob | null>((resolve) => {
          try {
            // preserveDrawingBuffer is off: draw synchronously, then read back in the same task.
            drawFrame();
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

    return () => {
      cancelAnimationFrame(rafId);
      stageApiRef.current = null;
      resizeObserver?.disconnect();
      canvas.removeEventListener('pointerdown', handlePointerDown);
      canvas.removeEventListener('pointermove', handlePointerMove);
      canvas.removeEventListener('pointerup', handlePointerUp);
      canvas.removeEventListener('pointercancel', handlePointerCancel);

      if (bundle.mainRig) disposeRobotRig(bundle.mainRig);
      bundle.mainRig = null;
      for (const lr of bundle.laneRigs) {
        disposeRobotRig(lr.rig);
        lr.tag?.material.map?.dispose();
        lr.tag?.material.dispose();
      }
      bundle.laneRigs = [];

      for (const arrow of forceArrows) {
        arrow.dispose();
      }
      accentLights.dispose();

      for (const d of disposables) {
        d.dispose();
      }

      controls.dispose();
      renderer.dispose();
      sceneBundleRef.current = null;
    };
  }, [canvasRef, frameRef, prevFrameRef, interpAlphaRef, iterationRef, stageApiRef, storyRef, arenaLanesRef]);

  // Rebuild the main MuJoCo robot/terrain rig whenever geomSpecs change
  useEffect(() => {
    const bundle = sceneBundleRef.current;
    if (!bundle) return;
    if (bundle.mainRig) disposeRobotRig(bundle.mainRig);
    bundle.resetTrail();
    const rig = createRobotRig(geomSpecs, robotRef.current, bundle.shared, { includeBalls: true });
    bundle.mujocoRoot.add(rig.group);
    bundle.mainRig = rig;
  }, [geomSpecs]);

  // Arena side-lane rigs (ARS + OpenAI ES), tinted & offset to their lanes
  useEffect(() => {
    const bundle = sceneBundleRef.current;
    if (!bundle) return;
    const disposeLanes = () => {
      for (const lr of bundle.laneRigs) {
        disposeRobotRig(lr.rig);
        lr.tag?.material.map?.dispose();
        lr.tag?.material.dispose();
        lr.tag?.removeFromParent();
      }
      bundle.laneRigs = [];
    };
    disposeLanes();
    if (!arenaActive || geomSpecs.length === 0) return;
    const robotSpecs = geomSpecs.filter((s) => s.role !== 'ball');
    for (const lane of ALGO_ARENA_LANES) {
      if (lane.algorithm === ARENA_MAIN_ALGORITHM) continue;
      const color = new THREE.Color(lane.color);
      const rig = createRobotRig(robotSpecs, robotRef.current, bundle.shared, { includeBalls: false, tint: color });
      rig.group.position.y = lane.laneY;
      rig.group.visible = false;
      bundle.mujocoRoot.add(rig.group);
      const tagTex = createNameTagTexture(lane.label, lane.color);
      let tag: THREE.Sprite | null = null;
      if (tagTex) {
        tag = new THREE.Sprite(new THREE.SpriteMaterial({ map: tagTex, transparent: true, depthWrite: false }));
        tag.scale.set(0.84, 0.21, 1);
        tag.visible = false;
        rig.group.add(tag);
      }
      bundle.laneRigs.push({ algorithm: lane.algorithm, color, rig, tag });
    }
    return disposeLanes;
  }, [arenaActive, geomSpecs]);

  const badgeToneClass =
    policyBadge.tone === 'champion'
      ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200'
      : policyBadge.tone === 'baseline'
        ? 'border-amber-400/45 bg-amber-500/15 text-amber-200'
        : policyBadge.tone === 'training'
          ? 'border-fuchsia-400/45 bg-fuchsia-500/15 text-fuchsia-200'
          : policyBadge.tone === 'story'
            ? 'border-violet-400/45 bg-violet-500/15 text-violet-200'
            : policyBadge.tone === 'arena'
              ? 'border-sky-400/45 bg-sky-500/15 text-sky-200'
              : 'border-cyan-400/45 bg-cyan-500/15 text-cyan-200';

  return (
    <div
      ref={stageRef}
      data-testid="three-stage"
      className={`relative overflow-hidden rounded-2xl border border-cyan-500/20 bg-[#060913] shadow-[0_20px_50px_-20px_rgba(0,0,0,0.9)] select-none ${ASPECT_STAGE_CLASSES[creatorConfig.aspect]}`}
    >
      <canvas
        ref={canvasRef}
        data-testid="three-canvas"
        className={`block h-full w-full ${
          perturbTool === 'cannon' ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'
        }`}
      />

      {webglUnavailable && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 bg-[#060913]/90 p-6 text-center">
          <Sparkles className="h-7 w-7 text-cyan-400" />
          <p className="text-sm font-semibold text-slate-200">3D WebGL Preview Unavailable in Headless Mode</p>
          <p className="max-w-sm text-xs text-slate-400">
            MuJoCo 4.1 physics &amp; neural policy telemetry continue running live below.
          </p>
        </div>
      )}

      {/* Top-left Glassmorphic Telemetry Pills (values written directly by the render loop) */}
      <div className="pointer-events-none absolute top-3 left-3 right-3 flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
          <div
            data-testid="hud-distance"
            className="rounded-lg border border-cyan-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Distance</div>
            <span ref={hudDistanceRef} className="block font-mono text-sm font-bold text-cyan-300 tabular-nums" />
          </div>

          <div
            data-testid="hud-speed"
            className="rounded-lg border border-sky-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Speed</div>
            <span ref={hudSpeedRef} className="block font-mono text-sm font-bold text-sky-300 tabular-nums" />
          </div>

          <div
            data-testid="hud-return"
            className="rounded-lg border border-emerald-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Return</div>
            <span ref={hudReturnRef} className="block font-mono text-sm font-bold text-emerald-300 tabular-nums" />
          </div>

          <div
            data-testid="hud-iteration"
            className="rounded-lg border border-violet-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Iter</div>
            <span ref={hudIterationRef} className="block font-mono text-sm font-bold text-violet-300 tabular-nums" />
          </div>
        </div>

        {/* Policy Mode Pill Badge */}
        <div className="flex flex-col items-end gap-1.5">
          <div
            data-testid="hud-policy-badge"
            className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold backdrop-blur-md ${badgeToneClass}`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                isTraining
                  ? 'animate-pulse bg-fuchsia-400'
                  : policyBadge.tone === 'baseline'
                    ? 'bg-amber-400'
                    : policyBadge.tone === 'story'
                      ? 'animate-pulse bg-violet-400'
                      : 'bg-emerald-400'
              }`}
            />
            <span>{policyBadge.label}</span>
          </div>
          <div className="rounded-md border border-white/10 bg-[#060913]/70 px-2 py-0.5 text-[10px] font-medium text-slate-300 backdrop-blur-md">
            {ROBOT_META_3D[robot].name} · <span ref={hudStatusRef} />
          </div>

          {arenaActive && (
            <div
              data-testid="algo-leaderboard"
              className="min-w-[178px] rounded-xl border border-sky-400/30 bg-[#060913]/85 p-2 backdrop-blur-md"
            >
              <div className="mb-1 flex items-center gap-1 text-[10px] font-bold tracking-wider text-slate-300 uppercase">
                <Trophy className="h-3 w-3 text-amber-300" />
                <span>3-Algo Race · Live</span>
              </div>
              {ALGO_ARENA_LANES.map((lane, i) => (
                <div
                  key={lane.algorithm}
                  data-testid={`algo-leaderboard-row-${i + 1}`}
                  ref={(el) => {
                    leaderRowRefs.current[i].row = el;
                  }}
                  className="flex items-center justify-between gap-3 font-mono text-[11px] font-bold tabular-nums"
                >
                  <span
                    ref={(el) => {
                      leaderRowRefs.current[i].label = el;
                    }}
                  />
                  <span
                    ref={(el) => {
                      leaderRowRefs.current[i].distance = el;
                    }}
                  />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Bottom Floating Camera Modes & 3D Perturbation Bar */}
      <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-end justify-between gap-2">
        {/* Camera Selector */}
        <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/10 bg-[#060913]/82 p-1 backdrop-blur-md">
          {(
            [
              { id: 'chase', label: 'Chase', icon: Video },
              { id: 'hero', label: 'Hero', icon: Camera },
              { id: 'side', label: 'Side', icon: Sparkles },
              { id: 'orbit', label: 'Orbit', icon: Orbit },
            ] as const
          ).map(({ id, label, icon: Icon }) => {
            const active = cameraMode === id;
            return (
              <button
                key={id}
                type="button"
                data-testid={`cam-${id}`}
                onClick={() => onCameraModeChange(id)}
                className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                  active
                    ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/50'
                    : 'text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {/* Perturbation Tool Switcher & Quick Cannon Fire */}
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="flex items-center gap-1 rounded-xl border border-white/10 bg-[#060913]/82 p-1 backdrop-blur-md">
            <button
              type="button"
              data-testid="tool-cannon"
              onClick={() => onPerturbToolChange('cannon')}
              className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                perturbTool === 'cannon'
                  ? 'bg-orange-500/25 text-orange-200 ring-1 ring-orange-400/50'
                  : 'text-slate-300 hover:bg-white/10 hover:text-white'
              }`}
            >
              <Crosshair className="h-3.5 w-3.5" />
              <span>Cannon</span>
            </button>
            <button
              type="button"
              data-testid="tool-tug"
              onClick={() => onPerturbToolChange('tug')}
              className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                perturbTool === 'tug'
                  ? 'bg-cyan-500/25 text-cyan-200 ring-1 ring-cyan-400/50'
                  : 'text-slate-300 hover:bg-white/10 hover:text-white'
              }`}
            >
              <Hand className="h-3.5 w-3.5" />
              <span>Spring Tug</span>
            </button>
          </div>

          <button
            type="button"
            data-testid="btn-fire-ball"
            onClick={onQuickFireBall}
            className="flex items-center gap-1.5 rounded-xl border border-orange-400/40 bg-gradient-to-r from-orange-500/30 to-rose-500/30 px-3 py-2 text-xs font-bold text-orange-100 shadow-lg backdrop-blur-md transition hover:from-orange-500/45 hover:to-rose-500/45 active:scale-95"
          >
            <Flame className="h-3.5 w-3.5 text-orange-300" />
            <span>Fire Ball</span>
          </button>

          {creatorConfig.watermark && (
            <div className="pointer-events-none hidden rounded-lg border border-white/10 bg-[#060913]/70 px-2 py-1 font-mono text-[11px] font-semibold text-cyan-300/80 backdrop-blur-md sm:block">
              {creatorConfig.watermark}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
