/**
 * Articulated 3D robotics embodiments simulated inside Google DeepMind MuJoCo WASM.
 */
export type RobotId3D = 'ant3d' | 'quadruped3d' | 'humanoid3d';

/**
 * 3D terrain geometries generated in MJCF scenes.
 */
export type Terrain3DId = 'flat' | 'bumps' | 'blocks' | 'ramps' | 'slalom';

/**
 * Gradient-free PhD policy-search and evolutionary RL algorithms running inside the WebWorker.
 */
export type Algorithm3DId = 'ars' | 'sep-cma-es' | 'openai-es';

/**
 * Interactive 3D WebGL camera framing presets.
 */
export type CameraMode3D = 'chase' | 'hero' | 'side' | 'orbit';

/**
 * Interactive 3D physics perturbation tool triggered directly inside the 3D scene.
 */
export type PerturbTool3D = 'cannon' | 'tug';

/**
 * Authoritative morphology & policy shape metadata for each 3D MuJoCo robot.
 * Observation layout invariant (11 + 2 * actDim):
 *   [torsoZ - nominalZ, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz, ...q_rel(actDim), ...qd(actDim)]
 * Wait — extended cleanly with foot/phase telemetry or kept strictly matching ROBOT_META_3D!
 */
export interface RobotMeta3D {
  id: RobotId3D;
  name: string;
  tagline: string;
  obsDim: number;
  actDim: number;
  actuatorLabels: string[];
  nominalTorsoZ: number;
  targetSpeed: number;
}

export const ROBOT_META_3D: Record<RobotId3D, RobotMeta3D> = {
  ant3d: {
    id: 'ant3d',
    name: 'Ant-3D Explorer',
    tagline: '8-DOF 3D spider quadruped mastering high-speed omnidirectional diagonal gaits',
    obsDim: 27,
    actDim: 8,
    actuatorLabels: [
      'FL-Hip',
      'FL-Ankle',
      'FR-Hip',
      'FR-Ankle',
      'BL-Hip',
      'BL-Ankle',
      'BR-Hip',
      'BR-Ankle',
    ],
    nominalTorsoZ: 0.48,
    targetSpeed: 1.6,
  },
  quadruped3d: {
    id: 'quadruped3d',
    name: 'Spot-X Quadruped',
    tagline: '8-DOF Boston-style quadruped robot dog learning dynamic trotting & disturbance recovery',
    obsDim: 27,
    actDim: 8,
    actuatorLabels: [
      'FL-Hip',
      'FL-Knee',
      'FR-Hip',
      'FR-Knee',
      'BL-Hip',
      'BL-Knee',
      'BR-Hip',
      'BR-Knee',
    ],
    nominalTorsoZ: 0.44,
    targetSpeed: 1.5,
  },
  humanoid3d: {
    id: 'humanoid3d',
    name: 'Humanoid-3D',
    tagline: '10-DOF 3D articulated biped balancing roll, pitch & yaw with active hip/knee/ankle torque',
    obsDim: 31,
    actDim: 10,
    actuatorLabels: [
      'L-HipY',
      'L-HipX',
      'L-Knee',
      'L-Ankle',
      'L-Arm',
      'R-HipY',
      'R-HipX',
      'R-Knee',
      'R-Ankle',
      'R-Arm',
    ],
    nominalTorsoZ: 1.02,
    targetSpeed: 1.2,
  },
};

/**
 * Complete RL simulation & optimization configuration shared between UI, Worker, and MuJoCo Env.
 */
export interface RL3DConfig {
  robot: RobotId3D;
  algorithm: Algorithm3DId;
  terrain: Terrain3DId;
  gravity: number;
  populationSize: number;
  eliteFraction: number;
  sigma: number;
  learningRate: number;
  hiddenLayers: [number, number];
  episodeSeconds: number;
  seed: number;
}

export const DEFAULT_RL3D_CONFIG: RL3DConfig = {
  robot: 'quadruped3d',
  algorithm: 'ars',
  terrain: 'flat',
  gravity: 9.81,
  populationSize: 24,
  eliteFraction: 0.35,
  sigma: 0.14,
  learningRate: 0.06,
  hiddenLayers: [16, 12],
  episodeSeconds: 8,
  seed: 20261212,
};

export type GeomShape3D = 'plane' | 'sphere' | 'capsule' | 'box' | 'cylinder';
export type GeomRole3D = 'ground' | 'obstacle' | 'torso' | 'limb' | 'foot' | 'ball' | 'sensor';

/**
 * Static geometry descriptor extracted from compiled MuJoCo MjModel for PBR mesh creation.
 */
export interface GeomVisualSpec {
  geomIndex: number;
  name: string;
  bodyName: string;
  shape: GeomShape3D;
  size: [number, number, number];
  rgba: [number, number, number, number];
  role: GeomRole3D;
  actuatorIndex?: number;
}

/**
 * Active ground or rigid-body contact point & estimated normal force vector in Z-up world coordinates.
 */
export interface ContactForce3D {
  pos: [number, number, number];
  force: [number, number, number];
  magnitude: number;
  geom1: number;
  geom2: number;
}

/**
 * Complete single-frame 3D physics + neural policy telemetry emitted to Three.js PBR renderer.
 */
export interface SimFrame3D {
  time: number;
  step: number;
  alive: boolean;
  distance: number;
  returnScore: number;
  torsoPos: [number, number, number];
  torsoQuat: [number, number, number, number]; // [w, x, y, z] MuJoCo convention
  torsoVel: [number, number, number];
  comPos: [number, number, number];
  geomPositions: Float32Array; // length = ngeom * 3
  geomQuaternions: Float32Array; // length = ngeom * 4 ([w, x, y, z] per geom, converted via MjData.geom_xmat)
  contactForces: ContactForce3D[];
  footPositions: Array<[number, number, number]>;
  actuatorTorques: number[];
  observations: number[];
  nnHidden1: number[];
  nnHidden2: number[];
  nnActions: number[];
  ballPositions: Array<[number, number, number]>;
}

/**
 * Trained 3D neural policy genome + optional online Welford observation normalization statistics.
 */
export interface PolicyGenome3D {
  id: string;
  weights: number[];
  layerSizes: number[];
  obsMean?: number[];
  obsStd?: number[];
  iteration: number;
  returnScore: number;
  distance: number;
  meanSpeed: number;
  survivedSeconds: number;
}

/**
 * Iteration summary metrics pushed to the telemetry dashboard.
 */
export interface IterationStats3D {
  iteration: number;
  bestReturn: number;
  meanReturn: number;
  bestDistance: number;
  meanSpeed: number;
  sigma: number;
  elapsedPhysicsSteps: number;
  champion: PolicyGenome3D;
}

/**
 * Pre-trained real MuJoCo 4.1.0 showcase preset ready for 1-tap playback and perturbation testing.
 */
export interface TrainedPreset3D {
  robot: RobotId3D;
  label: string;
  config: Partial<RL3DConfig>;
  baseline: PolicyGenome3D;
  champion: PolicyGenome3D;
  history: IterationStats3D[];
  milestones: Array<{ iteration: number; genome: PolicyGenome3D }>;
}

/**
 * Creator Studio aspect framing ratios.
 */
export type CreatorAspect3D = 'studio' | 'reels-9-16' | 'youtube-16-9' | 'square-1-1';

/**
 * Creator Studio 3D overlay & social video export options.
 */
export interface CreatorConfig3D {
  aspect: CreatorAspect3D;
  showForces: boolean;
  showComProjection: boolean;
  showTrails: boolean;
  showBrainHud: boolean;
  watermark: string;
}

export const DEFAULT_CREATOR_CONFIG_3D: CreatorConfig3D = {
  aspect: 'studio',
  showForces: true,
  showComProjection: true,
  showTrails: true,
  showBrainHud: true,
  watermark: '@xayn0',
};

/**
 * One-tap gravity presets (m/s^2, positive = downward).
 */
export const GRAVITY_PRESETS_3D: ReadonlyArray<{ id: string; label: string; gravity: number }> = [
  { id: 'earth', label: 'Earth', gravity: 9.81 },
  { id: 'moon', label: 'Moon', gravity: 1.62 },
  { id: 'mars', label: 'Mars', gravity: 3.71 },
  { id: 'heavy', label: '2x Heavy', gravity: 19.62 },
];

/**
 * Live playback speed multipliers applied to the fixed-timestep physics accumulator.
 */
export const PLAYBACK_SPEEDS_3D: ReadonlyArray<{ value: number; label: string }> = [
  { value: 0.5, label: '0.5x Slow-Mo' },
  { value: 1, label: '1x' },
  { value: 1.5, label: '1.5x' },
];
