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
  TRAINED_PRESETS_3D,
  exportPolicyJson,
  forwardPolicy,
  getPolicyLayerSizes,
  importPolicyJson,
} from './rl';
import { CONTROL_DT, MujocoRobotEnv, RLWorkerClient } from './sim';
import { studioSfx } from './audio/sfx';
import { ThreeSceneCanvas, type HudTelemetrySnapshot } from './components/ThreeSceneCanvas';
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
  const [hud, setHud] = useState<HudTelemetrySnapshot>({
    distance: 0,
    speed: 0,
    returnScore: 0,
    iteration: INITIAL_PRESET.champion.iteration,
    alive: true,
    time: 0,
  });

  // Imperative refs for zero-lag 60fps simulation & WebWorker orchestration
  const envRef = useRef<MujocoRobotEnv | null>(null);
  const envGenRef = useRef(0);
  const snapshotGenRef = useRef(0);
  const trainLoopTokenRef = useRef(0);
  const workerRef = useRef<RLWorkerClient | null>(null);
  const frameRef = useRef<SimFrame3D | null>(null);
  const obsRef = useRef<number[]>([]);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const configRef = useRef<RL3DConfig>(INITIAL_CONFIG);
  const activeGenomeRef = useRef<PolicyGenome3D>(INITIAL_PRESET.champion);
  const pendingChampionRef = useRef<PolicyGenome3D | null>(null);
  const trainingRef = useRef(false);
  const useBaselineRef = useRef(false);
  const milestoneViewRef = useRef<{ genome: PolicyGenome3D; label: string } | null>(null);
  const iterationRef = useRef<number>(INITIAL_PRESET.champion.iteration);
  const bestReturnRef = useRef<number>(INITIAL_PRESET.champion.returnScore);
  const resetHoldRef = useRef(0);

  configRef.current = config;
  useBaselineRef.current = useBaseline;
  milestoneViewRef.current = milestoneView;
  iterationRef.current = iteration;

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

        const initObs = nextEnv.reset();
        obsRef.current = initObs;
        resetHoldRef.current = 0;
        const initialFrame = nextEnv.getCurrentFrame();
        frameRef.current = initialFrame;
        setGeomSpecs(nextEnv.getGeomSpecs());
        setHud({
          distance: initialFrame.distance,
          speed: Math.hypot(initialFrame.torsoVel[0], initialFrame.torsoVel[1]),
          returnScore: initialFrame.returnScore,
          iteration: iterationRef.current,
          alive: initialFrame.alive,
          time: initialFrame.time,
        });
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
  }, [envKey, showToast]);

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

  // Main-thread 60fps fixed-timestep physics loop (CONTROL_DT = 0.016, dt <= 0.05, max 3 substeps)
  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();
    let accumulator = 0;
    let lastHudSync = 0;

    const tick = (ts: number) => {
      rafId = requestAnimationFrame(tick);
      const frameDt = Math.min(0.05, Math.max(0, (ts - lastTs) / 1000));
      lastTs = ts;

      const env = envRef.current;
      if (!env) return;

      accumulator += frameDt;
      let steps = 0;

      while (accumulator >= CONTROL_DT && steps < 3) {
        accumulator -= CONTROL_DT;
        steps += 1;

        const episodeDone = !env.isAlive || env.time >= configRef.current.episodeSeconds;
        if (episodeDone) {
          resetHoldRef.current += CONTROL_DT;
          if (resetHoldRef.current >= 0.85) {
            // Smoothly adopt newly arrived champion at episode boundary
            if (pendingChampionRef.current && !useBaselineRef.current && !milestoneViewRef.current) {
              activeGenomeRef.current = pendingChampionRef.current;
              pendingChampionRef.current = null;
            }
            obsRef.current = env.reset();
            resetHoldRef.current = 0;
            frameRef.current = env.getCurrentFrame();
          }
          continue;
        }

        const genome = activeGenomeRef.current;
        const obs = obsRef.current;
        const fwd = forwardPolicy(
          genome.weights,
          genome.layerSizes,
          obs,
          genome.obsMean,
          genome.obsStd,
        );
        const res = env.step(fwd.actions, { hidden1: fwd.hidden1, hidden2: fwd.hidden2 });
        frameRef.current = res.frame;
        obsRef.current = res.frame.observations;
      }

      // Cap residual accumulator so background tab wakeups stay smooth
      if (accumulator > CONTROL_DT * 3) accumulator = 0;

      if (ts - lastHudSync >= 85 && frameRef.current) {
        lastHudSync = ts;
        const f = frameRef.current;
        setHud({
          distance: f.distance,
          speed: Math.max(0, f.torsoVel[0]),
          returnScore: f.returnScore,
          iteration: iterationRef.current,
          alive: f.alive,
          time: f.time,
        });
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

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

      if (!useBaselineRef.current && !milestoneViewRef.current) {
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

    if (envRef.current) {
      obsRef.current = envRef.current.reset();
      resetHoldRef.current = 0;
      frameRef.current = envRef.current.getCurrentFrame();
    }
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
  }, [applyWorkerSnapshot, showToast]);

  const handleToggleBaseline = useCallback(() => {
    const next = !useBaselineRef.current;
    setUseBaseline(next);
    setMilestoneView(null);
    pendingChampionRef.current = null;

    const preset = TRAINED_PRESETS_3D[configRef.current.robot];
    activeGenomeRef.current = next ? preset.baseline : champion;

    if (envRef.current) {
      obsRef.current = envRef.current.reset();
      resetHoldRef.current = 0;
      frameRef.current = envRef.current.getCurrentFrame();
    }
    showToast(next ? 'Comparing Gen 1 Baseline (Untrained)' : 'Restored Champion Policy');
  }, [champion, showToast]);

  const handleSelectMilestone = useCallback(
    (genome: PolicyGenome3D, label: string) => {
      const isChamp = genome.id === champion.id;
      setUseBaseline(false);
      setMilestoneView(isChamp ? null : { genome, label });
      pendingChampionRef.current = null;
      activeGenomeRef.current = genome;

      if (envRef.current) {
        obsRef.current = envRef.current.reset();
        resetHoldRef.current = 0;
        frameRef.current = envRef.current.getCurrentFrame();
      }
      showToast(`Playing ${label} (${genome.distance.toFixed(2)} m)`);
    },
    [champion.id, showToast],
  );

  // Asynchronous Train Live loop inside WebWorker (zero main-thread jank)
  const handleToggleTrainLive = useCallback(() => {
    if (trainingRef.current) {
      trainingRef.current = false;
      ++trainLoopTokenRef.current;
      setIsTraining(false);
      if (pendingChampionRef.current && !useBaselineRef.current && !milestoneViewRef.current) {
        activeGenomeRef.current = pendingChampionRef.current;
        pendingChampionRef.current = null;
      }
      return;
    }

    const worker = workerRef.current;
    if (!worker) return;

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
  }, [applyWorkerSnapshot, showToast]);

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
    if (pendingChampionRef.current && !useBaselineRef.current && !milestoneViewRef.current) {
      activeGenomeRef.current = pendingChampionRef.current;
      pendingChampionRef.current = null;
    }
    obsRef.current = envRef.current.reset();
    resetHoldRef.current = 0;
    frameRef.current = envRef.current.getCurrentFrame();
  }, []);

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
      if (envRef.current) {
        obsRef.current = envRef.current.reset();
        resetHoldRef.current = 0;
        frameRef.current = envRef.current.getCurrentFrame();
      }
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
  }, [applyWorkerSnapshot, showToast]);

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
      if (envRef.current) {
        obsRef.current = envRef.current.reset();
        resetHoldRef.current = 0;
        frameRef.current = envRef.current.getCurrentFrame();
      }
      studioSfx.playPresetLoaded();
      showToast(`Imported policy (${genome.id})`);
    },
    [applyWorkerSnapshot, showToast],
  );

  const policyBadge = useMemo(() => {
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
  }, [useBaseline, milestoneView, isTraining, iteration, champion.distance]);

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
          canvasRef={canvasRef}
          hud={hud}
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
