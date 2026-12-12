import type { PolicyGenome3D, TrainedPreset3D } from '../types/rl3d';

/**
 * One chapter of the "Evolution Story (Fall -> Learn -> Sprint)" reel: a real baked milestone
 * policy replayed live for `durationSec` seconds of simulated time.
 */
export interface EvolutionStoryStage {
  key: 'untrained' | 'early' | 'balance' | 'champion';
  generation: number;
  title: string;
  genome: PolicyGenome3D;
  durationSec: number;
  /** Cinematic chapter banner headline, e.g. "GEN 1 · 0.37m". */
  headline: string;
}

const fmtHeadline = (generation: number, genome: PolicyGenome3D): string =>
  `GEN ${generation} · ${genome.distance.toFixed(2)}m`;

/**
 * Builds the 4 story chapters from a trained preset's real milestones:
 *   1. Gen 1 baseline (untrained)           ~3.2 s
 *   2. first milestone after Gen 1          ~3.5 s
 *   3. latest milestone in Gen 25-50        ~4.0 s
 *   4. evolved champion (final generation)  ~6.0 s
 * Missing milestones fall back to the nearest available genome so the reel always has 4 chapters.
 */
export function buildEvolutionStory(preset: TrainedPreset3D): EvolutionStoryStage[] {
  const milestones = [...preset.milestones]
    .filter((m) => m.genome.id !== preset.champion.id && m.iteration > 1)
    .sort((a, b) => a.iteration - b.iteration);
  const lastGeneration = preset.history.reduce(
    (m, h) => Math.max(m, h.iteration),
    Math.max(1, preset.champion.iteration),
  );

  const early = milestones[0] ?? { iteration: Math.max(2, preset.baseline.iteration), genome: preset.baseline };
  const midCandidates = milestones.filter((m) => m.iteration >= 25 && m.iteration <= 50);
  const mid =
    midCandidates[midCandidates.length - 1] ??
    milestones.find((m) => m.iteration > early.iteration) ??
    early;

  const stage = (
    key: EvolutionStoryStage['key'],
    generation: number,
    title: string,
    genome: PolicyGenome3D,
    durationSec: number,
  ): EvolutionStoryStage => ({ key, generation, title, genome, durationSec, headline: fmtHeadline(generation, genome) });

  return [
    stage('untrained', 1, 'Untrained', preset.baseline, 3.2),
    stage('early', early.iteration, 'Early Gait', early.genome, 3.5),
    stage('balance', mid.iteration, 'Finding Balance', mid.genome, 4.0),
    stage('champion', lastGeneration, 'Evolved Champion', preset.champion, 6.0),
  ];
}

/** Total loop length of a story in simulated seconds. */
export function evolutionStoryDuration(stages: readonly EvolutionStoryStage[]): number {
  return stages.reduce((s, st) => s + st.durationSec, 0);
}

/** Mutable playback cursor owned by the simulation loop (never React state). */
export interface EvolutionStoryRuntime {
  stages: EvolutionStoryStage[];
  index: number;
  elapsed: number;
}
