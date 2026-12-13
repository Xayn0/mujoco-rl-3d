import { describe, expect, it } from 'vitest';
import trainedPresetsJson from '../data/trained-presets.json';
import arenaPresetsJson from '../data/arena-presets.json';
import { ALGO_PRESETS_3D } from '../algoPresets';
import {
  PRESET_ROBOTS,
  TRAINED_PRESETS_FORMAT,
  decodeArenaPresets,
  decodeTrainedPresets,
  encodeTrainedPreset,
  formatPresetJson,
} from '../presetFormat';
import { TRAINED_PRESETS_3D } from '../presets';

const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;

describe('baked preset JSON format', () => {
  it('decodes every robot with shared genome references between history, milestones and champion', () => {
    for (const robot of PRESET_ROBOTS) {
      const preset = TRAINED_PRESETS_3D[robot];
      expect(preset.robot).toBe(robot);
      expect(preset.history.length).toBeGreaterThan(0);
      const known = new Set([preset.baseline, preset.champion, ...preset.milestones.map((m) => m.genome)]);
      for (const row of preset.history) expect(known.has(row.champion)).toBe(true);
      expect(preset.milestones.some((m) => m.genome === preset.champion)).toBe(true);
      expect(ALGO_PRESETS_3D[robot]['sep-cma-es']).toBe(preset.champion);
    }
  });

  it('round-trips: encode(decode(file)) reproduces the committed JSON byte for byte', () => {
    const file = clone(trainedPresetsJson) as { presets: Record<string, { iterations: number }> };
    const reEncoded = {
      ...file,
      presets: Object.fromEntries(
        PRESET_ROBOTS.map((r) => [r, encodeTrainedPreset(TRAINED_PRESETS_3D[r], file.presets[r].iterations)]),
      ),
    };
    expect(formatPresetJson(reEncoded)).toBe(formatPresetJson(trainedPresetsJson));
  });

  it('rejects malformed data with a path to the offending field', () => {
    const wrongFormat = { ...clone(trainedPresetsJson), format: 'something-else' };
    expect(() => decodeTrainedPresets(wrongFormat)).toThrow(/\$\.format/);

    const shortWeights = clone(trainedPresetsJson);
    shortWeights.presets.ant3d.genomes.champion.weights.pop();
    expect(() => decodeTrainedPresets(shortWeights)).toThrow(/ant3d\.genomes\.champion\.weights/);

    const danglingRef = clone(trainedPresetsJson);
    (danglingRef.presets.humanoid3d.history[0] as unknown[])[7] = 'missing-genome';
    expect(() => decodeTrainedPresets(danglingRef)).toThrow(/humanoid3d\.history\[0\]\[7\]/);

    const nonFinite = clone(arenaPresetsJson) as unknown as {
      presets: { quadruped3d: { ars: { genome: { weights: unknown[] } } } };
    };
    nonFinite.presets.quadruped3d.ars.genome.weights[3] = 'NaN';
    expect(() => decodeArenaPresets(nonFinite)).toThrow(/quadruped3d\.ars\.genome\.weights\[3\]/);
  });

  it('keeps plain-value arrays on one line', () => {
    const text = formatPresetJson({ format: TRAINED_PRESETS_FORMAT, a: [1, 2, 3], nested: { b: ['x', 0.5] } });
    expect(text).toContain('"a": [1,2,3]');
    expect(text).toContain('"b": ["x",0.5]');
  });
});
