import * as THREE from 'three';
import type { RobotId3D } from '../../types/rl3d';

/** Anything owning GPU resources that must be released when the stage unmounts. */
export type Disposable = { dispose: () => void };

/** Studio IBL strength applied per robot material (scene.environment would also light the dark floor). */
export const ROBOT_ENV_INTENSITY = 0.38;

export const FORCE_POOL_SIZE = 16;
export const TRAIL_MAX_POINTS = 240;
export const SHOCKWAVE_POOL_SIZE = 6;
export const SHOCKWAVE_DURATION = 0.58;
/** HUD DOM readouts are refreshed at ~15 Hz rather than every frame. */
export const HUD_INTERVAL_MS = 66;
/** Geom displacements larger than this between two physics frames are snapped, not interpolated. */
export const TELEPORT_SQ = 0.75 * 0.75;
export const RUNWAY_LIGHTS_PER_SIDE = 44;
export const MAX_PIXEL_RATIO = 1.5;

export const POS_TORQUE_COLOR = new THREE.Color(0x22d3ee);
export const NEG_TORQUE_COLOR = new THREE.Color(0xf43f5e);
export const SUPPORT_SAFE_COLOR = new THREE.Color(0x10b981);
export const SUPPORT_WARN_COLOR = new THREE.Color(0xf59e0b);
export const LED_ALERT_COLOR = new THREE.Color(0xf43f5e);
export const STUDIO_LED_COLOR = new THREE.Color(0x22d3ee);

/** Contact-disc shadow radius per robot (MuJoCo metres). */
export const SHADOW_FOOTPRINT: Record<RobotId3D, number> = { quadruped3d: 0.95, ant3d: 1.25, humanoid3d: 0.62 };

export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
