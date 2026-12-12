import { useEffect, useRef, useState, type RefObject } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  ROBOT_META_3D,
  type CameraMode3D,
  type CreatorConfig3D,
  type GeomVisualSpec,
  type PerturbTool3D,
  type RobotId3D,
  type SimFrame3D,
} from '../types/rl3d';
import { Camera, Crosshair, Flame, Hand, Orbit, Sparkles, Video } from 'lucide-react';

export interface HudTelemetrySnapshot {
  distance: number;
  speed: number;
  returnScore: number;
  iteration: number;
  alive: boolean;
  time: number;
}

export interface ThreeSceneCanvasProps {
  robot: RobotId3D;
  geomSpecs: GeomVisualSpec[];
  frameRef: RefObject<SimFrame3D | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  hud: HudTelemetrySnapshot;
  cameraMode: CameraMode3D;
  onCameraModeChange: (mode: CameraMode3D) => void;
  perturbTool: PerturbTool3D;
  onPerturbToolChange: (tool: PerturbTool3D) => void;
  creatorConfig: CreatorConfig3D;
  policyBadge: { label: string; tone: 'champion' | 'baseline' | 'milestone' | 'training' };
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
}

interface ShockwaveSlot {
  mesh: THREE.Mesh;
  material: THREE.MeshBasicMaterial;
  active: boolean;
  age: number;
}

const FORCE_POOL_SIZE = 16;
const TRAIL_MAX_POINTS = 240;
const SHOCKWAVE_POOL_SIZE = 6;
const SHOCKWAVE_DURATION = 0.58;
const MAX_HULL_VERTS = 16;

const POS_TORQUE_COLOR = new THREE.Color(0x22d3ee);
const NEG_TORQUE_COLOR = new THREE.Color(0xf43f5e);
const SUPPORT_SAFE_COLOR = new THREE.Color(0x10b981);
const SUPPORT_WARN_COLOR = new THREE.Color(0xf59e0b);

function createBlueprintFloorTexture(): THREE.CanvasTexture | null {
  try {
    const size = 512;
    const texCanvas = document.createElement('canvas');
    texCanvas.width = size;
    texCanvas.height = size;
    const ctx = texCanvas.getContext('2d');
    if (!ctx) return null;

    ctx.fillStyle = '#090e1c';
    ctx.fillRect(0, 0, size, size);

    // Subtle radial tile vignette for obsidian depth
    const grad = ctx.createRadialGradient(size / 2, size / 2, 24, size / 2, size / 2, size * 0.72);
    grad.addColorStop(0, 'rgba(30, 58, 138, 0.14)');
    grad.addColorStop(1, 'rgba(6, 9, 19, 0.18)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, size, size);

    // Minor 0.25m subgrid
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.11)';
    ctx.lineWidth = 1;
    const subStep = size / 4;
    for (let i = 1; i < 4; i++) {
      const p = i * subStep + 0.5;
      ctx.beginPath();
      ctx.moveTo(p, 0);
      ctx.lineTo(p, size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, p);
      ctx.lineTo(size, p);
      ctx.stroke();
    }

    // Major 1m blueprint grid border
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.34)';
    ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, size - 2, size - 2);

    // Corner intersection crosshair ticks
    ctx.fillStyle = 'rgba(103, 232, 249, 0.7)';
    ctx.fillRect(0, 0, 10, 2);
    ctx.fillRect(0, 0, 2, 10);

    const texture = new THREE.CanvasTexture(texCanvas);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    texture.repeat.set(160, 160);
    texture.anisotropy = 8;
    texture.colorSpace = THREE.SRGBColorSpace;
    return texture;
  } catch {
    return null;
  }
}

function createDistanceLabelTexture(meters: number): THREE.CanvasTexture | null {
  try {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 96;
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.fillStyle = 'rgba(6, 182, 212, 0.14)';
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
    ctx.lineWidth = 3;
    ctx.fillRect(8, 12, c.width - 16, c.height - 24);
    ctx.strokeRect(8, 12, c.width - 16, c.height - 24);
    ctx.fillStyle = '#67e8f9';
    ctx.font = '700 44px Inter, ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${meters}m`, c.width / 2, c.height / 2 + 2);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  } catch {
    return null;
  }
}

function buildGeomGeometry(spec: GeomVisualSpec): THREE.BufferGeometry {
  const [sx, sy, sz] = spec.size;
  switch (spec.shape) {
    case 'capsule':
      return new THREE.CapsuleGeometry(Math.max(0.01, sx), Math.max(0.01, sy * 2), 10, 18).rotateX(Math.PI / 2);
    case 'cylinder':
      return new THREE.CylinderGeometry(Math.max(0.01, sx), Math.max(0.01, sx), Math.max(0.01, sy * 2), 18).rotateX(
        Math.PI / 2,
      );
    case 'sphere':
      return new THREE.SphereGeometry(Math.max(0.01, sx), 20, 16);
    case 'box':
    default:
      return new THREE.BoxGeometry(
        Math.max(0.01, sx * 2),
        Math.max(0.01, sy * 2),
        Math.max(0.01, sz * 2),
      );
  }
}

function buildGeomMaterial(spec: GeomVisualSpec): THREE.MeshStandardMaterial {
  if (spec.role === 'sensor') {
    return new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      metalness: 0.25,
      roughness: 0.14,
      emissive: 0x22d3ee,
      emissiveIntensity: 1.55,
    });
  }
  if (spec.role === 'torso') {
    return new THREE.MeshStandardMaterial({
      color: 0x253248,
      metalness: 0.76,
      roughness: 0.26,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.12,
    });
  }
  if (spec.role === 'foot') {
    return new THREE.MeshStandardMaterial({
      color: 0x10b981,
      metalness: 0.42,
      roughness: 0.34,
      emissive: 0x10b981,
      emissiveIntensity: 0.55,
    });
  }
  if (spec.role === 'ball') {
    return new THREE.MeshStandardMaterial({
      color: 0xf97316,
      metalness: 0.62,
      roughness: 0.2,
      emissive: 0xff4500,
      emissiveIntensity: 1.35,
    });
  }
  if (spec.role === 'obstacle') {
    return new THREE.MeshStandardMaterial({
      color: 0x334155,
      metalness: 0.56,
      roughness: 0.32,
      emissive: 0x0284c7,
      emissiveIntensity: 0.18,
    });
  }
  // Actuated or structural limb
  const baseColor =
    spec.actuatorIndex !== undefined
      ? 0x64748b
      : new THREE.Color(spec.rgba[0], spec.rgba[1], spec.rgba[2]).getHex();
  return new THREE.MeshStandardMaterial({
    color: baseColor,
    metalness: 0.72,
    roughness: 0.28,
    emissive: 0x06b6d4,
    emissiveIntensity: 0.1,
  });
}

function cross2(ox: number, oy: number, ax: number, ay: number, bx: number, by: number): number {
  return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
}

/**
 * In-place 2D convex hull (Monotone Chain) writing up to MAX_HULL_VERTS points into outX / outY.
 * Zero per-frame heap allocations.
 */
function computeConvexHull2D(
  ptsX: Float32Array,
  ptsY: Float32Array,
  count: number,
  idxScratch: Int32Array,
  lowerScratch: Int32Array,
  upperScratch: Int32Array,
  outX: Float32Array,
  outY: Float32Array,
): number {
  if (count <= 0) return 0;
  for (let i = 0; i < count; i++) idxScratch[i] = i;
  // Insertion sort (count <= 8 feet)
  for (let i = 1; i < count; i++) {
    const key = idxScratch[i];
    const kx = ptsX[key];
    const ky = ptsY[key];
    let j = i - 1;
    while (j >= 0) {
      const pj = idxScratch[j];
      if (ptsX[pj] > kx || (ptsX[pj] === kx && ptsY[pj] > ky)) {
        idxScratch[j + 1] = pj;
        j--;
      } else {
        break;
      }
    }
    idxScratch[j + 1] = key;
  }

  if (count <= 2) {
    for (let i = 0; i < count; i++) {
      outX[i] = ptsX[idxScratch[i]];
      outY[i] = ptsY[idxScratch[i]];
    }
    return count;
  }

  let lLen = 0;
  for (let i = 0; i < count; i++) {
    const p = idxScratch[i];
    while (lLen >= 2) {
      const a = lowerScratch[lLen - 2];
      const b = lowerScratch[lLen - 1];
      if (cross2(ptsX[a], ptsY[a], ptsX[b], ptsY[b], ptsX[p], ptsY[p]) <= 0) lLen--;
      else break;
    }
    lowerScratch[lLen++] = p;
  }

  let uLen = 0;
  for (let i = count - 1; i >= 0; i--) {
    const p = idxScratch[i];
    while (uLen >= 2) {
      const a = upperScratch[uLen - 2];
      const b = upperScratch[uLen - 1];
      if (cross2(ptsX[a], ptsY[a], ptsX[b], ptsY[b], ptsX[p], ptsY[p]) <= 0) uLen--;
      else break;
    }
    upperScratch[uLen++] = p;
  }

  let outLen = 0;
  for (let i = 0; i < lLen - 1 && outLen < MAX_HULL_VERTS; i++) {
    const p = lowerScratch[i];
    outX[outLen] = ptsX[p];
    outY[outLen] = ptsY[p];
    outLen++;
  }
  for (let i = 0; i < uLen - 1 && outLen < MAX_HULL_VERTS; i++) {
    const p = upperScratch[i];
    outX[outLen] = ptsX[p];
    outY[outLen] = ptsY[p];
    outLen++;
  }
  return outLen;
}

function isPointInsideConvexPolygon(
  px: number,
  py: number,
  hullX: Float32Array,
  hullY: Float32Array,
  n: number,
): boolean {
  if (n === 0) return false;
  if (n === 1) return Math.hypot(px - hullX[0], py - hullY[0]) < 0.16;
  if (n === 2) {
    const dx = hullX[1] - hullX[0];
    const dy = hullY[1] - hullY[0];
    const len2 = dx * dx + dy * dy;
    const t = len2 > 1e-6 ? Math.max(0, Math.min(1, ((px - hullX[0]) * dx + (py - hullY[0]) * dy) / len2)) : 0;
    return Math.hypot(px - (hullX[0] + t * dx), py - (hullY[0] + t * dy)) < 0.16;
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    if (cross2(hullX[i], hullY[i], hullX[j], hullY[j], px, py) < -0.02) {
      return false;
    }
  }
  return true;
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
  canvasRef,
  hud,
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

  // Refs synced from latest props for zero-rebind RAF & pointer handlers
  const cameraModeRef = useRef<CameraMode3D>(cameraMode);
  const perturbToolRef = useRef<PerturbTool3D>(perturbTool);
  const creatorConfigRef = useRef<CreatorConfig3D>(creatorConfig);
  const robotRef = useRef<RobotId3D>(robot);
  const onFireBallRef = useRef(onFireBall);
  const onSpringTugRef = useRef(onSpringTug);

  cameraModeRef.current = cameraMode;
  perturbToolRef.current = perturbTool;
  creatorConfigRef.current = creatorConfig;
  robotRef.current = robot;
  onFireBallRef.current = onFireBall;
  onSpringTugRef.current = onSpringTug;

  // Imperative handles into the Three.js scene
  const sceneBundleRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    mujocoRoot: THREE.Group;
    geomGroup: THREE.Group;
    geomRecords: GeomMeshRecord[];
    triggerShockwave: (x: number, y: number) => void;
    resetTrail: () => void;
    tugTargetMj: [number, number, number] | null;
  } | null>(null);

  const prevShockTriggerRef = useRef(shockwaveTrigger);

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

  // Mount Three.js engine ONCE with single ResizeObserver ([] deps)
  useEffect(() => {
    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglUnavailable(true);
      return;
    }

    setWebglUnavailable(false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    const disposables: Array<{ dispose: () => void }> = [];

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#060913');
    scene.fog = new THREE.Fog('#060913', 14, 48);

    const initW = Math.max(1, stage.clientWidth || 720);
    const initH = Math.max(1, stage.clientHeight || 480);
    renderer.setSize(initW, initH, false);

    const camera = new THREE.PerspectiveCamera(46, initW / initH, 0.08, 120);
    camera.position.set(-2.6, 1.85, 2.35);

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 1.1;
    controls.maxDistance = 14;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.target.set(0.4, 0.45, 0);
    controls.enabled = cameraModeRef.current === 'orbit';

    // 3-point robotics lab lighting
    const hemiLight = new THREE.HemisphereLight(0x7dd3fc, 0x0f172a, 1.05);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xf8fafc, 2.15);
    keyLight.position.set(4.5, 9.5, 6.0);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.left = -8;
    keyLight.shadow.camera.right = 8;
    keyLight.shadow.camera.top = 8;
    keyLight.shadow.camera.bottom = -8;
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 28;
    keyLight.shadow.bias = -0.0005;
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
    floorMesh.position.set(0, 0, 0);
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

    // Dynamic MuJoCo geoms container
    const geomGroup = new THREE.Group();
    mujocoRoot.add(geomGroup);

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

    const bundle = {
      renderer,
      scene,
      camera,
      controls,
      mujocoRoot,
      geomGroup,
      geomRecords: [] as GeomMeshRecord[],
      triggerShockwave,
      resetTrail,
      tugTargetMj: null as [number, number, number] | null,
    };
    sceneBundleRef.current = bundle;

    // Scratch buffers (zero per-frame allocations)
    const scratchVecA = new THREE.Vector3();
    const scratchVecB = new THREE.Vector3();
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
          })
        : null;
    resizeObserver?.observe(stage);

    // 60fps Three.js Render Loop
    let rafId = 0;
    let lastTs = performance.now();

    const animate = (ts: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;

      const frame = frameRef.current;
      const cfg = creatorConfigRef.current;
      const mode = cameraModeRef.current;

      controls.enabled = mode === 'orbit' && !draggingTug;

      if (frame) {
        const pos = frame.geomPositions;
        const quat = frame.geomQuaternions;
        const torques = frame.actuatorTorques;
        const actions = frame.nnActions;
        const records = bundle.geomRecords;

        // 1) Sync all MuJoCo geom meshes & live torque emissive glow
        for (let i = 0; i < records.length; i++) {
          const rec = records[i];
          const g = rec.spec.geomIndex;
          const p3 = g * 3;
          const q4 = g * 4;
          if (p3 + 2 >= pos.length || q4 + 3 >= quat.length) continue;

          const gx = pos[p3];
          const gy = pos[p3 + 1];
          const gz = pos[p3 + 2];

          if (rec.spec.role === 'ball') {
            const visible = gz >= -1.0;
            rec.mesh.visible = visible;
            if (!visible) continue;
          }

          rec.mesh.position.set(gx, gy, gz);
          rec.mesh.quaternion.set(quat[q4 + 1], quat[q4 + 2], quat[q4 + 3], quat[q4]);

          if (rec.spec.actuatorIndex !== undefined) {
            const aIdx = rec.spec.actuatorIndex;
            const tq = aIdx < torques.length ? torques[aIdx] : 0;
            const actVal = aIdx < actions.length ? actions[aIdx] : 0;
            const signedSignal = Math.abs(tq) > 0.05 ? tq : actVal;
            rec.material.emissive.copy(signedSignal >= 0 ? POS_TORQUE_COLOR : NEG_TORQUE_COLOR);
            const mag = Math.min(1.55, 0.08 + Math.abs(actVal) * 0.75 + Math.min(0.75, Math.abs(tq) * 0.04));
            rec.material.emissiveIntensity = mag;
          }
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

        // Keep floor tiled seamlessly & shadow key light centered on robot X
        const rx = frame.torsoPos[0];
        const ry = frame.torsoPos[2]; // Three.js Y = MuJoCo Z
        const rz = -frame.torsoPos[1]; // Three.js Z = -MuJoCo Y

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
          const cx = frame.comPos[0];
          const cy = frame.comPos[1];
          const cz = frame.comPos[2];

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
          tugPositions[0] = frame.torsoPos[0];
          tugPositions[1] = frame.torsoPos[1];
          tugPositions[2] = frame.torsoPos[2];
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

        // 6) Smooth Camera Tracking
        const isTall = robotRef.current === 'humanoid3d';
        const heightBias = isTall ? 0.38 : 0.0;
        const alpha = 1 - Math.exp(-6.5 * dt);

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
              controls.target.set(rx, Math.max(0.35, ry * 0.7), rz);
            }
          } else {
            controls.target.set(rx, Math.max(0.35, ry * 0.7), rz);
          }
          controls.update();
        } else {
          if (mode === 'chase') {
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
          camera.position.lerp(scratchDesiredCam, alpha);
          scratchCamTarget.lerp(scratchDesiredTarget, alpha);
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

      // Suppress unused scratchVecB warning while keeping ready
      scratchVecB.set(0, 0, 0);

      renderer.render(scene, camera);
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver?.disconnect();
      canvas.removeEventListener('pointerdown', handlePointerDown);
      canvas.removeEventListener('pointermove', handlePointerMove);
      canvas.removeEventListener('pointerup', handlePointerUp);
      canvas.removeEventListener('pointercancel', handlePointerCancel);

      // Dispose dynamic robot geom meshes
      for (const rec of bundle.geomRecords) {
        rec.mesh.geometry.dispose();
        rec.material.dispose();
      }
      bundle.geomRecords = [];

      // Dispose force arrows
      for (const arrow of forceArrows) {
        arrow.dispose();
      }

      // Dispose all static scene resources
      for (const d of disposables) {
        d.dispose();
      }

      controls.dispose();
      renderer.dispose();
      sceneBundleRef.current = null;
    };
  }, [canvasRef, frameRef]);

  // Rebuild dynamic MuJoCo robot/terrain meshes whenever geomSpecs change
  useEffect(() => {
    const bundle = sceneBundleRef.current;
    if (!bundle) return;

    // Clean previous meshes
    for (const rec of bundle.geomRecords) {
      bundle.geomGroup.remove(rec.mesh);
      rec.mesh.geometry.dispose();
      rec.material.dispose();
    }
    bundle.geomRecords = [];
    bundle.resetTrail();

    for (const spec of geomSpecs) {
      if (spec.shape === 'plane' || spec.role === 'ground') continue;
      const geometry = buildGeomGeometry(spec);
      const material = buildGeomMaterial(spec);
      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = spec.role !== 'sensor';
      mesh.receiveShadow = true;
      if (spec.role === 'ball') {
        mesh.visible = false;
      }
      bundle.geomGroup.add(mesh);
      bundle.geomRecords.push({ spec, mesh, material });
    }
  }, [geomSpecs]);

  const badgeToneClass =
    policyBadge.tone === 'champion'
      ? 'border-emerald-400/45 bg-emerald-500/15 text-emerald-200'
      : policyBadge.tone === 'baseline'
        ? 'border-amber-400/45 bg-amber-500/15 text-amber-200'
        : policyBadge.tone === 'training'
          ? 'border-fuchsia-400/45 bg-fuchsia-500/15 text-fuchsia-200'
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

      {/* Top-left Glassmorphic Telemetry Pills */}
      <div className="pointer-events-none absolute top-3 left-3 right-3 flex flex-wrap items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
          <div
            data-testid="hud-distance"
            className="rounded-lg border border-cyan-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Distance</div>
            <div className="font-mono text-sm font-bold text-cyan-300 tabular-nums">{hud.distance.toFixed(2)} m</div>
          </div>

          <div
            data-testid="hud-speed"
            className="rounded-lg border border-sky-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Speed</div>
            <div className="font-mono text-sm font-bold text-sky-300 tabular-nums">{hud.speed.toFixed(2)} m/s</div>
          </div>

          <div
            data-testid="hud-return"
            className="rounded-lg border border-emerald-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Return</div>
            <div className="font-mono text-sm font-bold text-emerald-300 tabular-nums">
              {hud.returnScore.toFixed(1)}
            </div>
          </div>

          <div
            data-testid="hud-iteration"
            className="rounded-lg border border-violet-400/25 bg-[#060913]/80 px-2.5 py-1.5 backdrop-blur-md"
          >
            <div className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">Iter</div>
            <div className="font-mono text-sm font-bold text-violet-300 tabular-nums">#{hud.iteration}</div>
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
                    : 'bg-emerald-400'
              }`}
            />
            <span>{policyBadge.label}</span>
          </div>
          <div className="rounded-md border border-white/10 bg-[#060913]/70 px-2 py-0.5 text-[10px] font-medium text-slate-300 backdrop-blur-md">
            {ROBOT_META_3D[robot].name} · {hud.alive ? 'Stable' : 'Resetting…'}
          </div>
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
