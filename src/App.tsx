import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_CREATOR_CONFIG_3D,
  DEFAULT_RL3D_CONFIG,
  ROBOT_META_3D,
  type CameraMode3D,
  type CreatorConfig3D,
  type GeomVisualSpec,
  type IterationStats3D,
  type PerturbTool3D,
  type PolicyGenome3D,
  type RL3DConfig,
  type RobotId3D,
  type SimFrame3D,
} from './types/rl3d';
import {
  ALGO_ARENA_LANES,
  ALGO_PRESETS_3D,
  ARENA_MAIN_ALGORITHM,
  TRAINED_PRESETS_3D,
  buildEvolutionStory,
  exportPolicyJson,
  forwardPolicy,
  getPolicyLayerSizes,
  importPolicyJson,
  type ArenaLaneView,
  type EvolutionStoryRuntime,
} from './rl';
import { CONTROL_DT, MujocoRobotEnv, RLWorkerClient } from './sim';
import { studioSfx } from './audio/sfx';
import { ThreeSceneCanvas, type StageApi } from './components/ThreeSceneCanvas';
import { PolicyHudCanvas } from './components/PolicyHudCanvas';
import { TelemetryChart } from './components/TelemetryChart';
import { ControlPanel } from './components/ControlPanel';
import { CreatorBar, deliverExportBlob } from './components/CreatorBar';
import { Cpu, ExternalLink, Volume2, VolumeX } from 'lucide-react';

const ROBOT_TABS: Array<{ id: RobotId3D; shortName: string }> = [
  { id: 'quadruped3d', shortName: 'Spot-X Quadruped' },
  { id: 'ant3d', shortName: 'Ant-3D Explorer' },
  { id: 'humanoid3d', shortName: 'Humanoid-3D' },
];

const CROSS_LINKS = [
  { label: 'NeuralLab ↗', href: 'https://xayn0.github.io/neural-lab-studio/' },
  { label: 'EvoBot 2D ↗', href: 'https://xayn0.github.io/evobot-studio/' },
  { label: 'PocketPlay ↗', href: 'https://xayn0.github.io/pocketplay-os/' },
];

function buildConfigForPreset(robot: RobotId3D, current?: RL3DConfig): RL3DConfig {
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

/** Seconds a finished episode is held on screen before every lane resets together. */
const EPISODE_RESET_HOLD = 0.85;
/** Max control steps per animation frame (keeps 1.5x playback smooth after a slow frame). */
const MAX_STEPS_PER_FRAME = 4;

/** Runtime state of one extra Arena lane: its own MujocoRobotEnv + policy + interpolation frames. */
interface ArenaLaneRuntime extends ArenaLaneView {
  env: MujocoRobotEnv;
  genome: PolicyGenome3D;
  obs: number[];
}

const isEpisodeDone = (env: MujocoRobotEnv, episodeSeconds: number): boolean =>
  !env.isAlive || env.time >= episodeSeconds;

function stepWithPolicy(env: MujocoRobotEnv, genome: PolicyGenome3D, obs: number[]): SimFrame3D {
  const fwd = forwardPolicy(genome.weights, genome.layerSizes, obs, genome.obsMean, genome.obsStd);
  return env.step(fwd.actions, { hidden1: fwd.hidden1, hidden2: fwd.hidden2 }).frame;
}

const INITIAL_ROBOT: RobotId3D = 'quadruped3d';
const INITIAL_PRESET = TRAINED_PRESETS_3D[INITIAL_ROBOT];
const INITIAL_CONFIG = buildConfigForPreset(INITIAL_ROBOT);

export function App() {
  const [config, setConfig] = useState<RL3DConfig>(INITIAL_CONFIG);
  const [champion, setChampion] = useState<PolicyGenome3D>(INITIAL_PRESET.champion);
  const [history, setHistory] = useState<IterationStats3D[]>(INITIAL_PRESET.history);
  const [milestones, setMilestones] = useState<Array<{ iteration: number; genome: PolicyGenome3D }>>(
    INITIAL_PRESET.milestones,
  );
  const [iteration, setIteration] = useState<number>(INITIAL_PRESET.champion.iteration);

  const [useBaseline, setUseBaseline] = useState(false);
  const [milestoneView, setMilestoneView] = useState<{ genome: PolicyGenome3D; label: string } | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [isBursting, setIsBursting] = useState(false);
  const [burstProgress, setBurstProgress] = useState<{ completed: number; total: number } | null>(null);
  const [workerBusy, setWorkerBusy] = useState(false);

  const [cameraMode, setCameraMode] = useState<CameraMode3D>('chase');
  const [perturbTool, setPerturbTool] = useState<PerturbTool3D>('cannon');
  const [creatorConfig, setCreatorConfig] = useState<CreatorConfig3D>(DEFAULT_CREATOR_CONFIG_3D);
  const [muted, setMuted] = useState(true);
  const [shockwaveTrigger, setShockwaveTrigger] = useState(0);
  const [geomSpecs, setGeomSpecs] = useState<GeomVisualSpec[]>([]);
  const [toast, setToast] = useState<string | null>(null);
  const [storyActive, setStoryActive] = useState(false);
  const [arenaActive, setArenaActive] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);

  // Imperative refs for zero-lag 60fps simulation & WebWorker orchestration
  const envRef = useRef<MujocoRobotEnv | null>(null);
  const envGenRef = useRef(0);
  const snapshotGenRef = useRef(0);
  const trainLoopTokenRef = useRef(0);
  const workerRef = useRef<RLWorkerClient | null>(null);
  const frameRef = useRef<SimFrame3D | null>(null);
  const prevFrameRef = useRef<SimFrame3D | null>(null);
  const interpAlphaRef = useRef(1);
  const simAccumulatorRef = useRef(0);
  const playbackSpeedRef = useRef(1);
  const storyRef = useRef<EvolutionStoryRuntime | null>(null);
  const arenaLanesRef = useRef<ArenaLaneRuntime[] | null>(null);
  const stageApiRef = useRef<StageApi | null>(null);
  const obsRef = useRef<number[]>([]);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const configRef = useRef<RL3DConfig>(INITIAL_CONFIG);
  const activeGenomeRef = useRef<PolicyGenome3D>(INITIAL_PRESET.champion);
  const championRef = useRef<PolicyGenome3D>(INITIAL_PRESET.champion);
  const pendingChampionRef = useRef<PolicyGenome3D | null>(null);
  const trainingRef = useRef(false);
  const useBaselineRef = useRef(false);
  const milestoneViewRef = useRef<{ genome: PolicyGenome3D; label: string } | null>(null);
  const iterationRef = useRef<number>(INITIAL_PRESET.champion.iteration);
  const bestReturnRef = useRef<number>(INITIAL_PRESET.champion.returnScore);
  const resetHoldRef = useRef(0);

  configRef.current = config;
  championRef.current = champion;
  playbackSpeedRef.current = playbackSpeed;
  useBaselineRef.current = useBaseline;
  milestoneViewRef.current = milestoneView;
  iterationRef.current = iteration;

  /** Resets the main env (and every Arena lane) to t = 0 with no interpolation across the jump. */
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
  }, []);

  /** Leaves Evolution Story / 3-Algo Arena so a manual policy choice takes over the main env. */
  const exitShowModes = useCallback(() => {
    storyRef.current = null;
    arenaLanesRef.current = null;
    setStoryActive(false);
    setArenaActive(false);
  }, []);

  const showToast = useCallback((message: string) => {
    setToast(message);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(null), 3200);
  }, []);

  // Cleanup toast timer & audio on unmount
  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      studioSfx.dispose();
    };
  }, []);

  // Build / rebuild live 60fps MujocoRobotEnv whenever robot, terrain, or gravity changes
  const envKey = `${config.robot}:${config.terrain}:${config.gravity.toFixed(2)}`;

  useEffect(() => {
    const gen = ++envGenRef.current;
    let disposed = false;

    const bootEnv = async () => {
      try {
        const nextEnv = await MujocoRobotEnv.createAbortable(
          configRef.current,
          () => disposed || gen !== envGenRef.current,
        );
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
        if (!disposed) {
          showToast(`MuJoCo init error: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
    };

    void bootEnv();

    return () => {
      disposed = true;
    };
  }, [envKey, resetAllEnvs, showToast]);

  // Dispose live env & WebWorker on unmount
  useEffect(() => {
    const client = new RLWorkerClient();
    workerRef.current = client;

    let cancelled = false;
    const bootGen = ++snapshotGenRef.current;
    const initWorker = async () => {
      try {
        const initP = client.init(INITIAL_CONFIG);
        const loadP = client.loadPreset(INITIAL_PRESET);
        await initP;
        const res = await loadP;
        if (cancelled || bootGen !== snapshotGenRef.current) return;
        const snap = res.snapshot;
        setChampion(snap.champion);
        setHistory(snap.history);
        setMilestones(snap.milestones);
        setIteration(snap.iteration);
        bestReturnRef.current = snap.champion.returnScore;
        if (!useBaselineRef.current && !milestoneViewRef.current) {
          activeGenomeRef.current = snap.champion;
        }
      } catch {
        // Preset is already loaded in main-thread state; worker will recover on next call.
      }
    };
    void initWorker();

    return () => {
      cancelled = true;
      trainingRef.current = false;
      envRef.current?.dispose();
      envRef.current = null;
      void client.dispose().catch(() => {});
      workerRef.current = null;
    };
  }, []);

  /** Only the plain champion view may hot-swap in a freshly trained champion. */
  const canAdoptChampion = (): boolean =>
    !useBaselineRef.current && !milestoneViewRef.current && !storyRef.current && !arenaLanesRef.current;

  /**
   * Fixed-timestep physics tick (CONTROL_DT = 16 ms) driven by the 3D stage's single RAF loop right
   * before renderer.render(). Never touches React state: the stage interpolates prev -> curr frames
   * with interpAlphaRef and writes the HUD straight into the DOM.
   */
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
            // Smoothly adopt newly arrived champion at episode boundary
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [resetAllEnvs],
  );

  // Evolution Story: (re)build the 4 chapters from the current robot's real baked milestones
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
  }, [storyActive, config.robot, resetAllEnvs]);

  // 3-Algo Arena: 2 extra MujocoRobotEnv lanes (ARS + OpenAI ES) beside the main Sep-CMA-ES env.
  // Rebuilt on robot / terrain / gravity changes; the extra envs are disposed on exit or rebuild.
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
  }, [arenaActive, envKey, resetAllEnvs, showToast]);

  // Apply snapshot updates from RLWorkerClient
  const applyWorkerSnapshot = useCallback(
    (
      snap: {
        champion: PolicyGenome3D;
        history: IterationStats3D[];
        milestones: Array<{ iteration: number; genome: PolicyGenome3D }>;
        iteration: number;
        championStale?: boolean;
      },
      adoptImmediately: boolean,
    ) => {
      const improved = !snap.championStale && snap.champion.returnScore > bestReturnRef.current + 1.5;
      if (improved) {
        bestReturnRef.current = snap.champion.returnScore;
        studioSfx.playNewRecord();
      }
      setChampion(snap.champion);
      setHistory(snap.history);
      setMilestones(snap.milestones);
      setIteration(snap.iteration);

      if (canAdoptChampion()) {
        if (adoptImmediately) {
          activeGenomeRef.current = snap.champion;
          pendingChampionRef.current = null;
        } else {
          // Queue smooth adoption at the next episode boundary while Train Live is running
          pendingChampionRef.current = snap.champion;
        }
      }
    },
    [],
  );

  // Switch robot tab -> automatically load TRAINED_PRESETS_3D[robot]
  const handleSelectRobot = useCallback(
    async (nextRobot: RobotId3D) => {
      if (nextRobot === configRef.current.robot) return;
      const gen = ++snapshotGenRef.current;
      ++trainLoopTokenRef.current;
      trainingRef.current = false;
      setIsTraining(false);
      setUseBaseline(false);
      setMilestoneView(null);
      pendingChampionRef.current = null;

      const preset = TRAINED_PRESETS_3D[nextRobot];
      const nextCfg = buildConfigForPreset(nextRobot, configRef.current);
      setConfig(nextCfg);
      setChampion(preset.champion);
      setHistory(preset.history);
      setMilestones(preset.milestones);
      setIteration(preset.champion.iteration);
      bestReturnRef.current = preset.champion.returnScore;
      activeGenomeRef.current = preset.champion;
      studioSfx.playPresetLoaded();
      showToast(`Loaded ${ROBOT_META_3D[nextRobot].name} Champion (${preset.champion.distance.toFixed(2)} m)`);

      const worker = workerRef.current;
      if (worker) {
        try {
          setWorkerBusy(true);
          const res = await worker.loadPreset(preset);
          if (gen !== snapshotGenRef.current) return;
          applyWorkerSnapshot(res.snapshot, true);
        } catch {
          // Local state already has preset
        } finally {
          if (gen === snapshotGenRef.current) {
            setWorkerBusy(false);
          }
        }
      }
    },
    [applyWorkerSnapshot, showToast],
  );

  const handleLoadPreset = useCallback(async () => {
    exitShowModes();
    const gen = ++snapshotGenRef.current;
    ++trainLoopTokenRef.current;
    trainingRef.current = false;
    setIsTraining(false);
    setUseBaseline(false);
    setMilestoneView(null);
    pendingChampionRef.current = null;

    const robot = configRef.current.robot;
    const preset = TRAINED_PRESETS_3D[robot];
    const nextCfg = buildConfigForPreset(robot, configRef.current);
    setConfig(nextCfg);
    setChampion(preset.champion);
    setHistory(preset.history);
    setMilestones(preset.milestones);
    setIteration(preset.champion.iteration);
    bestReturnRef.current = preset.champion.returnScore;
    activeGenomeRef.current = preset.champion;

    resetAllEnvs();
    studioSfx.playPresetLoaded();
    showToast(`Loaded ${ROBOT_META_3D[robot].name} Champion`);

    const worker = workerRef.current;
    if (worker) {
      try {
        setWorkerBusy(true);
        const res = await worker.loadPreset(preset);
        if (gen !== snapshotGenRef.current) return;
        applyWorkerSnapshot(res.snapshot, true);
      } catch {
        // Ignore
      } finally {
        if (gen === snapshotGenRef.current) {
          setWorkerBusy(false);
        }
      }
    }
  }, [applyWorkerSnapshot, exitShowModes, resetAllEnvs, showToast]);

  const handleToggleBaseline = useCallback(() => {
    exitShowModes();
    const next = !useBaselineRef.current;
    setUseBaseline(next);
    setMilestoneView(null);
    pendingChampionRef.current = null;

    const preset = TRAINED_PRESETS_3D[configRef.current.robot];
    activeGenomeRef.current = next ? preset.baseline : champion;

    resetAllEnvs();
    showToast(next ? 'Comparing Gen 1 Baseline (Untrained)' : 'Restored Champion Policy');
  }, [champion, exitShowModes, resetAllEnvs, showToast]);

  const handleSelectMilestone = useCallback(
    (genome: PolicyGenome3D, label: string) => {
      exitShowModes();
      const isChamp = genome.id === champion.id;
      setUseBaseline(false);
      setMilestoneView(isChamp ? null : { genome, label });
      pendingChampionRef.current = null;
      activeGenomeRef.current = genome;

      resetAllEnvs();
      showToast(`Playing ${label} (${genome.distance.toFixed(2)} m)`);
    },
    [champion.id, exitShowModes, resetAllEnvs, showToast],
  );

  // Asynchronous Train Live loop inside WebWorker (zero main-thread jank)
  const handleToggleTrainLive = useCallback(() => {
    if (trainingRef.current) {
      trainingRef.current = false;
      ++trainLoopTokenRef.current;
      setIsTraining(false);
      if (pendingChampionRef.current && canAdoptChampion()) {
        activeGenomeRef.current = pendingChampionRef.current;
        pendingChampionRef.current = null;
      }
      return;
    }

    const worker = workerRef.current;
    if (!worker) return;

    exitShowModes();
    const token = ++trainLoopTokenRef.current;
    const startGen = snapshotGenRef.current;
    trainingRef.current = true;
    setIsTraining(true);
    setUseBaseline(false);
    setMilestoneView(null);

    const loop = async () => {
      while (trainingRef.current && trainLoopTokenRef.current === token) {
        try {
          const res = await worker.stepIteration();
          if (snapshotGenRef.current !== startGen) {
            break;
          }
          if (!trainingRef.current || trainLoopTokenRef.current !== token) {
            applyWorkerSnapshot(res.snapshot, true);
            break;
          }
          applyWorkerSnapshot(res.snapshot, false);
        } catch (err) {
          if (trainLoopTokenRef.current === token && snapshotGenRef.current === startGen) {
            trainingRef.current = false;
            setIsTraining(false);
            showToast(`Training error: ${err instanceof Error ? err.message : String(err)}`);
          }
          break;
        }
      }
    };
    void loop();
  }, [applyWorkerSnapshot, exitShowModes, showToast]);

  const handleTurboBurst = useCallback(async () => {
    const worker = workerRef.current;
    if (!worker || isBursting) return;

    const burstGen = snapshotGenRef.current;
    if (trainingRef.current) {
      trainingRef.current = false;
      ++trainLoopTokenRef.current;
      setIsTraining(false);
    }

    setIsBursting(true);
    setBurstProgress({ completed: 0, total: 5 });
    setUseBaseline(false);
    setMilestoneView(null);

    try {
      const res = await worker.stepBurst(5, (progress) => {
        if (burstGen !== snapshotGenRef.current) return;
        setBurstProgress({ completed: progress.completed, total: progress.total });
        setIteration(progress.stats.iteration);
      });
      if (burstGen !== snapshotGenRef.current) return;
      applyWorkerSnapshot(res.snapshot, true);
      showToast(`+5 Iterations complete · Best ${res.snapshot.champion.distance.toFixed(2)} m`);
    } catch (err) {
      if (burstGen === snapshotGenRef.current) {
        showToast(`Burst error: ${err instanceof Error ? err.message : String(err)}`);
      }
    } finally {
      setIsBursting(false);
      setBurstProgress(null);
    }
  }, [applyWorkerSnapshot, isBursting, showToast]);

  const handleResetEpisode = useCallback(() => {
    if (!envRef.current) return;
    if (pendingChampionRef.current && canAdoptChampion()) {
      activeGenomeRef.current = pendingChampionRef.current;
      pendingChampionRef.current = null;
    }
    if (storyRef.current) {
      storyRef.current.elapsed = 0;
    }
    resetAllEnvs();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resetAllEnvs]);

  const handleResetTraining = useCallback(async () => {
    const gen = ++snapshotGenRef.current;
    ++trainLoopTokenRef.current;
    trainingRef.current = false;
    setIsTraining(false);
    setUseBaseline(false);
    setMilestoneView(null);
    pendingChampionRef.current = null;

    const worker = workerRef.current;
    if (!worker) return;
    try {
      setWorkerBusy(true);
      const res = await worker.reset(configRef.current);
      if (gen !== snapshotGenRef.current) return;
      bestReturnRef.current = -Infinity;
      applyWorkerSnapshot(res.snapshot, true);
      resetAllEnvs();
      showToast('Reset RL trainer to fresh Xavier policy');
    } catch (err) {
      if (gen === snapshotGenRef.current) {
        showToast(`Reset error: ${err instanceof Error ? err.message : String(err)}`);
      }
    } finally {
      if (gen === snapshotGenRef.current) {
        setWorkerBusy(false);
      }
    }
  }, [applyWorkerSnapshot, resetAllEnvs, showToast]);

  const handleConfigPatch = useCallback((patch: Partial<RL3DConfig>) => {
    if (patch.terrain !== undefined || patch.gravity !== undefined || patch.episodeSeconds !== undefined) {
      bestReturnRef.current = -Infinity;
    }
    setConfig((prev) => ({ ...prev, ...patch }));
    const worker = workerRef.current;
    if (worker) {
      void worker.updateConfig(patch).catch(() => {});
    }
  }, []);

  const handleFireBall = useCallback(
    (origin: [number, number, number], target: [number, number, number]) => {
      envRef.current?.fireBall(origin, target, 13.5);
      setShockwaveTrigger((c) => c + 1);
      studioSfx.playCannonFire();
    },
    [],
  );

  const handleQuickFireBall = useCallback(() => {
    const f = frameRef.current;
    const tx = f ? f.torsoPos[0] : 0;
    const ty = f ? f.torsoPos[1] : 0;
    const tz = f ? f.torsoPos[2] : ROBOT_META_3D[configRef.current.robot].nominalTorsoZ;
    const side = Math.random() > 0.5 ? 1 : -1;
    const origin: [number, number, number] = [tx + 1.9, ty + side * 2.1, Math.max(0.55, tz + 0.55)];
    const target: [number, number, number] = [tx + 0.2, ty, tz];
    handleFireBall(origin, target);
  }, [handleFireBall]);

  const handleSpringTug = useCallback((target: [number, number, number] | null) => {
    envRef.current?.setSpringTug(target);
    if (target) studioSfx.playTugPulse();
  }, []);

  const handleToggleSound = useCallback(() => {
    const nextMuted = studioSfx.toggleMuted();
    setMuted(nextMuted);
    if (!nextMuted) studioSfx.playPresetLoaded();
  }, []);

  const handleExportPolicy = useCallback(() => {
    const json = exportPolicyJson(activeGenomeRef.current, configRef.current);
    const blob = new Blob([json], { type: 'application/json' });
    const filename = `mujoco-rl3d-${configRef.current.robot}-iter${iterationRef.current}.json`;
    void deliverExportBlob(blob, filename, 'application/json', showToast);
  }, [showToast]);

  const handleImportPolicyText = useCallback(
    async (jsonText: string) => {
      const parsed = importPolicyJson(jsonText);
      if (!parsed) {
        showToast('Invalid or incompatible policy JSON file.');
        return;
      }

      const { genome, configPatch } = parsed;
      const merged: RL3DConfig = {
        ...configRef.current,
        ...configPatch,
        hiddenLayers: configPatch.hiddenLayers ?? configRef.current.hiddenLayers,
      };
      const targetMeta = ROBOT_META_3D[merged.robot];
      if (targetMeta.obsDim !== genome.layerSizes[0] || targetMeta.actDim !== genome.layerSizes[3]) {
        showToast(`Incompatible policy: expected ${targetMeta.obsDim}×${targetMeta.actDim} for ${targetMeta.name}.`);
        return;
      }

      exitShowModes();
      const gen = ++snapshotGenRef.current;
      ++trainLoopTokenRef.current;
      trainingRef.current = false;
      setIsTraining(false);
      setUseBaseline(false);
      setMilestoneView(null);
      pendingChampionRef.current = null;

      setConfig(merged);
      bestReturnRef.current = -Infinity;

      const worker = workerRef.current;
      if (worker) {
        try {
          setWorkerBusy(true);
          await worker.updateConfig(merged);
          const injectRes = await worker.injectPolicy(genome.weights, genome.obsMean, genome.obsStd);
          if (gen !== snapshotGenRef.current) return;
          applyWorkerSnapshot(injectRes.snapshot, true);
        } catch (err) {
          if (gen === snapshotGenRef.current) {
            showToast(`Import failed: ${err instanceof Error ? err.message : String(err)}`);
          }
          return;
        } finally {
          if (gen === snapshotGenRef.current) {
            setWorkerBusy(false);
          }
        }
      } else {
        setChampion(genome);
        setHistory([]);
        setMilestones([]);
        setIteration(genome.iteration);
        activeGenomeRef.current = genome;
      }

      if (gen !== snapshotGenRef.current) return;
      resetAllEnvs();
      studioSfx.playPresetLoaded();
      showToast(`Imported policy (${genome.id})`);
    },
    [applyWorkerSnapshot, exitShowModes, resetAllEnvs, showToast],
  );

  const handleToggleStory = useCallback(() => {
    if (storyActive) {
      storyRef.current = null;
      setStoryActive(false);
      activeGenomeRef.current = championRef.current;
      resetAllEnvs();
      showToast('Evolution Story stopped · Champion restored');
      return;
    }
    arenaLanesRef.current = null;
    setArenaActive(false);
    setUseBaseline(false);
    setMilestoneView(null);
    setStoryActive(true);
    studioSfx.playPresetLoaded();
    showToast('Evolution Story: Gen 1 falls → learns → sprints');
  }, [storyActive, resetAllEnvs, showToast]);

  const handleToggleArena = useCallback(() => {
    if (arenaActive) {
      arenaLanesRef.current = null;
      setArenaActive(false);
      activeGenomeRef.current = championRef.current;
      resetAllEnvs();
      showToast('3-Algo Race closed');
      return;
    }
    storyRef.current = null;
    setStoryActive(false);
    setUseBaseline(false);
    setMilestoneView(null);
    setArenaActive(true);
    studioSfx.playPresetLoaded();
    showToast('3-Algo Race: ARS V2-t vs Sep-CMA-ES vs OpenAI ES');
  }, [arenaActive, resetAllEnvs, showToast]);

  const captureFramePng = useCallback(
    () => stageApiRef.current?.captureFramePng() ?? Promise.resolve(null),
    [],
  );

  const policyBadge = useMemo(() => {
    if (storyActive) {
      return { label: 'Evolution Story · Fall → Learn → Sprint', tone: 'story' as const };
    }
    if (arenaActive) {
      return { label: '3-Algo Race · Live MuJoCo', tone: 'arena' as const };
    }
    if (useBaseline) {
      return { label: 'Gen 1 Baseline (Untrained)', tone: 'baseline' as const };
    }
    if (milestoneView) {
      return { label: `Milestone · ${milestoneView.label}`, tone: 'milestone' as const };
    }
    if (isTraining) {
      return { label: `Live RL · Iter #${iteration}`, tone: 'training' as const };
    }
    return {
      label: `Trained Champion · ${champion.distance.toFixed(2)} m`,
      tone: 'champion' as const,
    };
  }, [storyActive, arenaActive, useBaseline, milestoneView, isTraining, iteration, champion.distance]);

  const activeLayerSizes = useMemo(
    () =>
      activeGenomeRef.current?.layerSizes?.length === 4
        ? activeGenomeRef.current.layerSizes
        : getPolicyLayerSizes(config.robot, config.hiddenLayers),
    [config.robot, config.hiddenLayers, champion],
  );

  const activeGenomeId = useBaseline
    ? TRAINED_PRESETS_3D[config.robot].baseline.id
    : milestoneView
      ? milestoneView.genome.id
      : champion.id;

  return (
    <div className="min-h-screen w-full max-w-full overflow-x-hidden bg-[#060913] text-slate-100">
      {/* Sticky Top Studio Header */}
      <header className="sticky top-0 z-30 border-b border-cyan-500/15 bg-[#060913]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2.5 px-3 py-2.5 sm:px-5">
          {/* Brand Title + MuJoCo Pill */}
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-cyan-400/40 bg-gradient-to-br from-cyan-500/25 to-violet-600/25">
              <Cpu className="h-4 w-4 text-cyan-300" />
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="truncate text-sm font-extrabold tracking-tight text-white sm:text-base">
                  MuJoCo RL 3D Studio
                </h1>
                <span className="rounded-full border border-cyan-400/35 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-bold tracking-wide text-cyan-300">
                  DeepMind MuJoCo 4.1 WASM
                </span>
              </div>
              <p className="hidden text-[11px] text-slate-400 sm:block">{ROBOT_META_3D[config.robot].tagline}</p>
            </div>
          </div>

          {/* 3 Robot Tabs */}
          <nav
            aria-label="3D Robots"
            className="flex flex-wrap items-center gap-1 rounded-xl border border-white/10 bg-[#0a1020] p-1"
          >
            {ROBOT_TABS.map((tab) => {
              const active = config.robot === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  data-testid={`robot-tab-${tab.id}`}
                  aria-pressed={active}
                  onClick={() => void handleSelectRobot(tab.id)}
                  className={`rounded-lg px-2.5 py-1.5 text-xs font-bold transition ${
                    active
                      ? 'bg-gradient-to-r from-cyan-500/30 to-sky-500/25 text-cyan-100 ring-1 ring-cyan-400/50'
                      : 'text-slate-300 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  {tab.shortName}
                </button>
              );
            })}
          </nav>

          {/* Right Controls: SFX Toggle + Ecosystem Cross-Links */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              data-testid="btn-sound-toggle"
              aria-pressed={!muted}
              aria-label={muted ? 'Unmute studio sound effects' : 'Mute studio sound effects'}
              onClick={handleToggleSound}
              className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
                muted
                  ? 'border-white/15 bg-white/5 text-slate-400 hover:text-slate-200'
                  : 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
              }`}
            >
              {muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
              <span>{muted ? 'SFX Off' : 'SFX On'}</span>
            </button>

            <div className="flex flex-wrap items-center gap-1">
              {CROSS_LINKS.map((link) => (
                <a
                  key={link.href}
                  href={link.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-0.5 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[11px] font-medium text-slate-300 transition hover:border-cyan-400/40 hover:text-cyan-200"
                >
                  <span>{link.label}</span>
                  <ExternalLink className="hidden h-2.5 w-2.5 opacity-60 sm:inline" />
                </a>
              ))}
            </div>
          </div>
        </div>
      </header>

      {/* Main Responsive Workspace */}
      <main className="mx-auto max-w-[1440px] space-y-4 px-3 py-4 sm:px-5">
        {toast && (
          <div
            role="status"
            data-testid="status-toast"
            className="rounded-xl border border-cyan-400/35 bg-cyan-950/70 px-3.5 py-2 text-xs font-semibold text-cyan-100 shadow-lg backdrop-blur-md"
          >
            {toast}
          </div>
        )}

        {/* 3D PBR Stage */}
        <ThreeSceneCanvas
          robot={config.robot}
          geomSpecs={geomSpecs}
          frameRef={frameRef}
          prevFrameRef={prevFrameRef}
          interpAlphaRef={interpAlphaRef}
          canvasRef={canvasRef}
          iterationRef={iterationRef}
          stageApiRef={stageApiRef}
          onSimTick={handleSimTick}
          storyRef={storyRef}
          arenaActive={arenaActive}
          arenaLanesRef={arenaLanesRef}
          cameraMode={cameraMode}
          onCameraModeChange={setCameraMode}
          perturbTool={perturbTool}
          onPerturbToolChange={setPerturbTool}
          creatorConfig={creatorConfig}
          policyBadge={policyBadge}
          isTraining={isTraining}
          shockwaveTrigger={shockwaveTrigger}
          onFireBall={handleFireBall}
          onQuickFireBall={handleQuickFireBall}
          onSpringTug={handleSpringTug}
        />

        {/* Creator Studio Bar */}
        <CreatorBar
          robot={config.robot}
          config={creatorConfig}
          canvasRef={canvasRef}
          captureFramePng={captureFramePng}
          onChange={(patch) => setCreatorConfig((prev) => ({ ...prev, ...patch }))}
          onStatusToast={showToast}
        />

        {/* Control Panel */}
        <ControlPanel
          config={config}
          isTraining={isTraining}
          isBursting={isBursting}
          burstProgress={burstProgress}
          useBaseline={useBaseline}
          workerBusy={workerBusy}
          storyActive={storyActive}
          arenaActive={arenaActive}
          playbackSpeed={playbackSpeed}
          onToggleStory={handleToggleStory}
          onToggleArena={handleToggleArena}
          onPlaybackSpeedChange={setPlaybackSpeed}
          onLoadPreset={() => void handleLoadPreset()}
          onToggleBaseline={handleToggleBaseline}
          onToggleTrainLive={handleToggleTrainLive}
          onTurboBurst={() => void handleTurboBurst()}
          onResetEpisode={handleResetEpisode}
          onResetTraining={() => void handleResetTraining()}
          onConfigPatch={handleConfigPatch}
          onExportPolicy={handleExportPolicy}
          onImportPolicyText={(txt) => void handleImportPolicyText(txt)}
        />

        {/* Telemetry & Live Neural Policy HUD Grid */}
        <section
          className={`grid grid-cols-1 gap-4 ${creatorConfig.showBrainHud ? 'lg:grid-cols-12' : ''}`}
        >
          <div className={creatorConfig.showBrainHud ? 'lg:col-span-7' : ''}>
            <TelemetryChart
              history={history}
              milestones={milestones}
              champion={champion}
              activeGenomeId={activeGenomeId}
              onSelectMilestone={handleSelectMilestone}
            />
          </div>

          {creatorConfig.showBrainHud && (
            <div className="lg:col-span-5">
              <PolicyHudCanvas robot={config.robot} frameRef={frameRef} layerSizes={activeLayerSizes} />
            </div>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
