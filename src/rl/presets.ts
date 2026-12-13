/**
 * Baked real-MuJoCo champions, one per robot (Sep-CMA-ES, 150 iterations, flat terrain, 8 s episodes).
 *
 * The weights live in `data/trained-presets.json`, written by `scripts/train-mujoco-presets.ts`.
 * They are bundled as a JSON module (not fetched) so the presets are available synchronously to the
 * UI, the tests and the headless scripts, and are validated once at module load.
 */
import type { RobotId3D, TrainedPreset3D } from '../types/rl3d';
import trainedPresetsJson from './data/trained-presets.json';
import { decodeTrainedPresets } from './presetFormat';

export const TRAINED_PRESETS_3D: Record<RobotId3D, TrainedPreset3D> = decodeTrainedPresets(trainedPresetsJson);
