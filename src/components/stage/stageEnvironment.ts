import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { ALGO_ARENA_LANES } from '../../rl/algoArena';
import { MAX_PIXEL_RATIO, POS_TORQUE_COLOR, RUNWAY_LIGHTS_PER_SIDE, type Disposable } from './constants';
import { createBlueprintFloorTexture, createDistanceLabelTexture } from './textures';

/**
 * Creates the WebGL renderer, or returns null when no WebGL context can be obtained (headless jsdom,
 * blocked GPU). Tone mapping, soft shadows and manual clears (for the story overlay pass) are set here.
 */
export function createStageRenderer(canvas: HTMLCanvasElement): THREE.WebGLRenderer | null {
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
    return null;
  }
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO));
  // Manual clears so the cinematic overlay can be composited on top inside the same frame.
  renderer.autoClear = false;
  return renderer;
}

/**
 * Dim studio image-based lighting so brushed metal parts read as PBR metals. Skipped on CPU software
 * WebGL (SwiftShader / llvmpipe), where PMREM baking is slow; direct lights still render the scene.
 */
export function createStudioEnvMap(renderer: THREE.WebGLRenderer, disposables: Disposable[]): THREE.Texture | null {
  try {
    const gl = renderer.getContext();
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const glRenderer = String(
      (dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : null) || gl.getParameter(gl.RENDERER) || '',
    );
    if (/swiftshader|llvmpipe|software/i.test(glRenderer)) return null;
    const pmrem = new THREE.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    const envTex = pmrem.fromScene(room, 0.04).texture;
    room.traverse((o) => {
      const mesh = o as THREE.Mesh;
      mesh.geometry?.dispose();
      (mesh.material as THREE.Material | undefined)?.dispose?.();
    });
    pmrem.dispose();
    disposables.push(envTex);
    return envTex;
  } catch {
    return null;
  }
}

export interface StageEnvironment {
  /** Z-up MuJoCo world, rotated into Three.js' Y-up frame. Everything simulated is parented here. */
  mujocoRoot: THREE.Group;
  /** Re-centres the tiled floor and the shadow-casting lights on the camera focus (Three.js x / z). */
  follow: (rx: number, rz: number) => void;
  /** Animates the runway light wave and toggles the arena lane stripes. */
  animate: (t: number, arenaOn: boolean) => void;
}

/** Three-point lab lighting, the blueprint floor, 5 m distance gates, runway lights and arena lane stripes. */
export function createStageEnvironment(scene: THREE.Scene, disposables: Disposable[]): StageEnvironment {
  scene.background = new THREE.Color('#060913');
  scene.fog = new THREE.Fog('#060913', 14, 48);

  scene.add(new THREE.HemisphereLight(0x7dd3fc, 0x0f172a, 1.05));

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

  // MuJoCo is Z-up, Three.js is Y-up.
  const mujocoRoot = new THREE.Group();
  mujocoRoot.rotation.x = -Math.PI / 2;
  scene.add(mujocoRoot);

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

  addDistanceGates(mujocoRoot, disposables);

  // Centre runway guide line along +X.
  const runwayGeo = new THREE.BoxGeometry(52, 0.03, 0.008);
  const runwayMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.24 });
  disposables.push(runwayGeo, runwayMat);
  const runwayLine = new THREE.Mesh(runwayGeo, runwayMat);
  runwayLine.position.set(22, 0, 0.004);
  mujocoRoot.add(runwayLine);

  const runwayLights = createRunwayLights(mujocoRoot, disposables);
  const laneStrips = createLaneStrips(mujocoRoot, disposables);

  return {
    mujocoRoot,
    follow: (rx, rz) => {
      floorMesh.position.x = Math.floor(rx / 4) * 4;
      keyLight.position.set(rx + 4.5, 9.5, rz + 6.0);
      keyLight.target.position.set(rx, 0.4, rz);
      keyLight.target.updateMatrixWorld();
      rimLight.position.set(rx - 5.5, 4.8, rz - 5.2);
      rimLight.target.position.set(rx, 0.5, rz);
      rimLight.target.updateMatrixWorld();
    },
    animate: (t, arenaOn) => {
      runwayLights.animate(t);
      for (const strip of laneStrips) strip.visible = arenaOn;
    },
  };
}

/** Glowing gate strips, pylons and labels every 5 m along +X up to 40 m. */
function addDistanceGates(root: THREE.Group, disposables: Disposable[]): void {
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
    root.add(strip);

    const leftPylon = new THREE.Mesh(pylonGeo, pylonMat);
    leftPylon.position.set(m, 2.25, 0.22);
    root.add(leftPylon);

    const rightPylon = new THREE.Mesh(pylonGeo, pylonMat);
    rightPylon.position.set(m, -2.25, 0.22);
    root.add(rightPylon);

    const labelTex = createDistanceLabelTexture(m);
    if (labelTex) {
      const labelMat = new THREE.MeshBasicMaterial({ map: labelTex, transparent: true, opacity: 0.9, depthWrite: false });
      disposables.push(labelTex, labelMat);
      const labelMesh = new THREE.Mesh(labelGeo, labelMat);
      labelMesh.position.set(m + 0.46, -1.7, 0.01);
      root.add(labelMesh);
    }
  }
}

/** Runway accent lights: one instanced draw call, with a soft light wave chasing along +X. */
function createRunwayLights(root: THREE.Group, disposables: Disposable[]): { animate: (t: number) => void } {
  const accentGeo = new THREE.BoxGeometry(0.16, 0.035, 0.012);
  const accentMat = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false });
  disposables.push(accentGeo, accentMat);
  const count = RUNWAY_LIGHTS_PER_SIDE * 2;
  const lights = new THREE.InstancedMesh(accentGeo, accentMat, count);
  disposables.push(lights);
  const xs = new Float32Array(count);
  const m4 = new THREE.Matrix4();
  for (let i = 0; i < count; i++) {
    const x = 0.5 + (i % RUNWAY_LIGHTS_PER_SIDE);
    const y = i < RUNWAY_LIGHTS_PER_SIDE ? 2.62 : -2.62;
    xs[i] = x;
    m4.makeTranslation(x, y, 0.007);
    lights.setMatrixAt(i, m4);
    lights.setColorAt(i, POS_TORQUE_COLOR);
  }
  lights.frustumCulled = false;
  root.add(lights);

  const color = new THREE.Color();
  const base = new THREE.Color(0x0e7490);
  return {
    animate: (t) => {
      for (let i = 0; i < count; i++) {
        const wave = Math.max(0, Math.sin(xs[i] * 0.55 - t * 3.2));
        const k = 0.25 + 0.75 * wave * wave * wave * wave;
        color.copy(base).lerp(POS_TORQUE_COLOR, k);
        lights.setColorAt(i, color);
      }
      if (lights.instanceColor) lights.instanceColor.needsUpdate = true;
    },
  };
}

/** Coloured lane stripes for the 3-algorithm arena (hidden outside the arena). */
function createLaneStrips(root: THREE.Group, disposables: Disposable[]): THREE.Mesh[] {
  const laneStripGeo = new THREE.BoxGeometry(60, 0.05, 0.006);
  disposables.push(laneStripGeo);
  return ALGO_ARENA_LANES.map((lane) => {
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
    root.add(strip);
    return strip;
  });
}
