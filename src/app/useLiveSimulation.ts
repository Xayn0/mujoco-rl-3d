import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { ALGO_ARENA_LANES, ALGO_PRESETS_3D, ARENA_MAIN_ALGORITHM, TRAINED_PRESETS_3D, buildEvolutionStory, forwardPolicy } from '../rl';
import { CONTROL_DT, MujocoRobotEnv } from '../sim';
import type { GeomVisualSpec, PolicyGenome3D, RL3DConfig, SimFrame3D } from '../types/rl3d';
import { useLatestRef } from '../hooks/useLatestRef';
import type { PlaybackMode } from './usePlaybackMode';

/** Seconds a finished episode is held on screen before every lane resets together. */
const EPISODE_RESET_HOLD = 0.85;
/** Max control steps per animation frame (keeps 1.5x playback smooth after a slow frame). */
const MAX_STEPS_PER_FRAME = 4;

const isEpisodeDone = (env: MujocoRobotEnv, episodeSeconds: number): boolean =>
  !env.isAlive || env.time >= episodeSeconds;

function stepWithPolicy(env: MujocoRobotEnv, genome: PolicyGenome3D, obs: number[]): SimFrame3D {
  const fwd = forwardPolicy(genome.weights, genome.layerSizes, obs, genome.obsMean, genome.obsStd);
  return env.step(fwd.actions, { hidden1: fwd.hidden1, hidden2: fwd.hidden2 }).frame;
}

export interface LiveSimulation {
  envRef: RefObject<MujocoRobotEnv | null>;
  /** Latest physics frame and the one before it (for render interpolation). */
  frameRef: RefObject<SimFrame3D | null>;
  prevFrameRef: RefObject<SimFrame3D | null>;
  /** Accumulator / CONTROL_DT in [0, 1]. */
  interpAlphaRef: RefObject<number>;
  geomSpecs: GeomVisualSpec[];
  /** Resets the main env (and every arena lane) to t = 0 with no interpolation across the jump. */
  resetAllEnvs: () => void;
  /** Fixed-timestep physics tick, called once per animation frame by the 3D stage. */
  handleSimTick: (frameDtSeconds: number) => void;
}

/**
 * The main-thread MuJoCo simulation that the user watches: one env for the selected robot plus two
 * extra envs in the 3-algorithm arena. Physics runs at a fixed CONTROL_DT driven by the stage's RAF
 * loop and never touches React state; env (re)creation follows robot / terrain / gravity changes.
 */
export function useLiveSimulation(
  config: RL3DConfig,
  playbackSpeed: number,
  mode: PlaybackMode,
  showToast: (message: string) => void,
): LiveSimulation {
  const { activeGenomeRef, pendingChampionRef, storyRef, arenaLanesRef, canAdoptChampion, storyActive, arenaActive } = mode;
  const [geomSpecs, setGeomSpecs] = useState<GeomVisualSpec[]>([]);

  const envRef = useRef<MujocoRobotEnv | null>(null);
  const envGenRef = useRef(0);
  const frameRef = useRef<SimFrame3D | null>(null);
  const prevFrameRef = useRef<SimFrame3D | null>(null);
  const interpAlphaRef = useRef(1);
  const simAccumulatorRef = useRef(0);
  const obsRef = useRef<number[]>([]);
  const resetHoldRef = useRef(0);
  const configRef = useLatestRef(config);
  const playbackSpeedRef = useLatestRef(playbackSpeed);

  const resetAllEnvs = useCallback(() => {
    const env = envRef.current;
    if (env) {
      obsRef.current = env.reset();
      const f = env.getCurrentFrame();
      frameRef.current = f;
      prevFrameRef.current = f;
    }
    resetHoldRef.current = 0;
    for (const lane of arenaLanesRef.current ?? []) {
      lane.obs = lane.env.reset();
      lane.frame = lane.env.getCurrentFrame();
      lane.prevFrame = lane.frame;
    }
  }, [arenaLanesRef]);

  // Build / rebuild the live env whenever robot, terrain or gravity changes.
  const envKey = `${config.robot}:${config.terrain}:${config.gravity.toFixed(2)}`;
  useEffect(() => {
    const gen = ++envGenRef.current;
    let disposed = false;
    const bootEnv = async () => {
      try {
        const nextEnv = await MujocoRobotEnv.createAbortable(configRef.current, () => disposed || gen !== envGenRef.current);
        if (!nextEnv) return;
        if (disposed || gen !== envGenRef.current) {
          nextEnv.dispose();
          return;
        }
        const prev = envRef.current;
        envRef.current = nextEnv;
        prev?.dispose();
        resetAllEnvs();
        setGeomSpecs(nextEnv.getGeomSpecs());
      } catch (err) {
        if (!disposed) showToast(`MuJoCo init error: ${err instanceof Error ? err.message : String(err)}`);
      }
    };
    void bootEnv();
    return () => {
      disposed = true;
    };
  }, [envKey, configRef, resetAllEnvs, showToast]);

  // Free the live env's WASM memory on unmount.
  useEffect(
    () => () => {
      envRef.current?.dispose();
      envRef.current = null;
    },
    [],
  );

  const handleSimTick = useCallback(
    (frameDtSeconds: number) => {
      const env = envRef.current;
      if (!env) return;
      const episodeSeconds = configRef.current.episodeSeconds;
      let accumulator = simAccumulatorRef.current + Math.min(0.05, frameDtSeconds) * playbackSpeedRef.current;
      let steps = 0;

      while (accumulator >= CONTROL_DT && steps < MAX_STEPS_PER_FRAME) {
        accumulator -= CONTROL_DT;
        steps += 1;
        prevFrameRef.current = frameRef.current;
        const lanes = arenaLanesRef.current;
        if (lanes) for (const lane of lanes) lane.prevFrame = lane.frame;

        // Evolution Story: advance the chapter clock; a new chapter swaps in its milestone policy.
        const story = storyRef.current;
        if (story) {
          story.elapsed += CONTROL_DT;
          const stage = story.stages[story.index];
          if (stage && story.elapsed >= stage.durationSec) {
            story.index = (story.index + 1) % story.stages.length;
            story.elapsed = 0;
            activeGenomeRef.current = story.stages[story.index].genome;
            resetAllEnvs();
            continue;
          }
        }

        const mainDone = isEpisodeDone(env, episodeSeconds);
        const lanesDone = !lanes || lanes.every((l) => isEpisodeDone(l.env, episodeSeconds));
        if (mainDone && lanesDone) {
          resetHoldRef.current += CONTROL_DT;
          if (resetHoldRef.current >= EPISODE_RESET_HOLD) {
            // Adopt a newly arrived champion at the episode boundary.
            if (pendingChampionRef.current && canAdoptChampion()) {
              activeGenomeRef.current = pendingChampionRef.current;
              pendingChampionRef.current = null;
            }
            resetAllEnvs();
          }
          continue;
        }

        if (!mainDone) {
          const frame = stepWithPolicy(env, activeGenomeRef.current, obsRef.current);
          frameRef.current = frame;
          obsRef.current = frame.observations;
        }
        if (lanes) {
          for (const lane of lanes) {
            if (isEpisodeDone(lane.env, episodeSeconds)) continue;
            const frame = stepWithPolicy(lane.env, lane.genome, lane.obs);
            lane.frame = frame;
            lane.obs = frame.observations;
          }
        }
      }

      // Drop residual backlog (background-tab wakeups) instead of fast-forwarding.
      if (accumulator > CONTROL_DT * MAX_STEPS_PER_FRAME) accumulator = 0;
      simAccumulatorRef.current = accumulator;
      interpAlphaRef.current = Math.max(0, Math.min(1, accumulator / CONTROL_DT));
    },
    [configRef, playbackSpeedRef, arenaLanesRef, storyRef, activeGenomeRef, pendingChampionRef, canAdoptChampion, resetAllEnvs],
  );

  // Evolution Story: (re)build the 4 chapters from the current robot's real baked milestones.
  useEffect(() => {
    if (!storyActive) return;
    const stages = buildEvolutionStory(TRAINED_PRESETS_3D[config.robot]);
    storyRef.current = { stages, index: 0, elapsed: 0 };
    activeGenomeRef.current = stages[0].genome;
    pendingChampionRef.current = null;
    resetAllEnvs();
    return () => {
      storyRef.current = null;
    };
  }, [storyActive, config.robot, storyRef, activeGenomeRef, pendingChampionRef, resetAllEnvs]);

  // 3-algorithm arena: two extra envs (ARS + OpenAI-ES) beside the main Sep-CMA-ES env, rebuilt on
  // robot / terrain / gravity changes and disposed on exit.
  useEffect(() => {
    if (!arenaActive) return;
    let disposed = false;
    const created: MujocoRobotEnv[] = [];
    const cfg = configRef.current;
    const robot = cfg.robot;

    const boot = async () => {
      try {
        const sideLanes = ALGO_ARENA_LANES.filter((l) => l.algorithm !== ARENA_MAIN_ALGORITHM);
        for (let i = 0; i < sideLanes.length; i++) {
          const env = await MujocoRobotEnv.createAbortable(cfg, () => disposed);
          if (!env) return;
          if (disposed) {
            env.dispose();
            return;
          }
          created.push(env);
        }
        arenaLanesRef.current = sideLanes.map((lane, i) => {
          const env = created[i];
          const obs = env.reset();
          const frame = env.getCurrentFrame();
          return { ...lane, env, genome: ALGO_PRESETS_3D[robot][lane.algorithm], obs, frame, prevFrame: frame };
        });
        activeGenomeRef.current = ALGO_PRESETS_3D[robot][ARENA_MAIN_ALGORITHM];
        pendingChampionRef.current = null;
        resetAllEnvs();
      } catch (err) {
        if (!disposed) showToast(`Arena init error: ${err instanceof Error ? err.message : String(err)}`);
      }
    };
    void boot();

    return () => {
      disposed = true;
      arenaLanesRef.current = null;
      for (const env of created) env.dispose();
    };
  }, [arenaActive, envKey, configRef, arenaLanesRef, activeGenomeRef, pendingChampionRef, resetAllEnvs, showToast]);

  return { envRef, frameRef, prevFrameRef, interpAlphaRef, geomSpecs, resetAllEnvs, handleSimTick };
}
