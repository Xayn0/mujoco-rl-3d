import { TRAINED_PRESETS_3D } from '../rl';
import { DEFAULT_RL3D_CONFIG, type RL3DConfig, type RobotId3D } from '../types/rl3d';

export const ROBOT_TABS: Array<{ id: RobotId3D; shortName: string }> = [
  { id: 'quadruped3d', shortName: 'Spot-X Quadruped' },
  { id: 'ant3d', shortName: 'Ant-3D Explorer' },
  { id: 'humanoid3d', shortName: 'Humanoid-3D' },
];

/** Training config for `robot`: defaults, then the current config, then the baked preset's own config. */
export function buildConfigForPreset(robot: RobotId3D, current?: RL3DConfig): RL3DConfig {
  const preset = TRAINED_PRESETS_3D[robot];
  const base = current ?? DEFAULT_RL3D_CONFIG;
  const hidden = preset.config.hiddenLayers ?? DEFAULT_RL3D_CONFIG.hiddenLayers;
  return {
    ...DEFAULT_RL3D_CONFIG,
    ...base,
    ...preset.config,
    robot,
    hiddenLayers: [hidden[0], hidden[1]],
  };
}

export const INITIAL_ROBOT: RobotId3D = 'quadruped3d';
export const INITIAL_PRESET = TRAINED_PRESETS_3D[INITIAL_ROBOT];
export const INITIAL_CONFIG = buildConfigForPreset(INITIAL_ROBOT);
