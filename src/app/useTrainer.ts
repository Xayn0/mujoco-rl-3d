import { useCallback, useEffect, useRef, useState, type Dispatch, type RefObject, type SetStateAction } from 'react';
import { TRAINED_PRESETS_3D, importPolicyJson } from '../rl';
import { RLWorkerClient } from '../sim';
import { studioSfx } from '../audio/sfx';
import { ROBOT_META_3D, type IterationStats3D, type PolicyGenome3D, type RL3DConfig, type RobotId3D } from '../types/rl3d';
import { useLatestRef } from '../hooks/useLatestRef';
import { INITIAL_CONFIG, INITIAL_PRESET, buildConfigForPreset } from './presetConfig';
import type { PlaybackMode } from './usePlaybackMode';

const BURST_ITERATIONS = 5;
/** Return improvement (over the best so far) that counts as a new record for the sound cue. */
const RECORD_MARGIN = 1.5;

interface WorkerSnapshot {
  champion: PolicyGenome3D;
  history: IterationStats3D[];
  milestones: Array<{ iteration: number; genome: PolicyGenome3D }>;
  iteration: number;
  championStale?: boolean;
}

export interface Trainer {
  champion: PolicyGenome3D;
  championRef: RefObject<PolicyGenome3D>;
  history: IterationStats3D[];
  milestones: Array<{ iteration: number; genome: PolicyGenome3D }>;
  iteration: number;
  iterationRef: RefObject<number>;
  isTraining: boolean;
  isBursting: boolean;
  burstProgress: { completed: number; total: number } | null;
  workerBusy: boolean;
  selectRobot: (robot: RobotId3D) => Promise<void>;
  loadPreset: () => Promise<void>;
  toggleTrainLive: () => void;
  turboBurst: () => Promise<void>;
  resetTraining: () => Promise<void>;
  patchConfig: (patch: Partial<RL3DConfig>) => void;
  importPolicyText: (jsonText: string) => Promise<void>;
}

/**
 * Owns the RL WebWorker (ARS / Sep-CMA-ES / OpenAI-ES rollouts in their own MuJoCo instance) and the
 * training state shown in the UI. Every async worker reply is checked against a generation counter so a
 * reply that arrives after the user switched robot / preset is dropped.
 */
export function useTrainer(
  config: RL3DConfig,
  setConfig: Dispatch<SetStateAction<RL3DConfig>>,
  mode: PlaybackMode,
  resetAllEnvs: () => void,
  showToast: (message: string) => void,
): Trainer {
  const { activeGenomeRef, pendingChampionRef, useBaselineRef, milestoneViewRef, canAdoptChampion, exitShowModes } = mode;
  const { setUseBaseline, setMilestoneView } = mode;

  const [champion, setChampion] = useState<PolicyGenome3D>(INITIAL_PRESET.champion);
  const [history, setHistory] = useState<IterationStats3D[]>(INITIAL_PRESET.history);
  const [milestones, setMilestones] = useState(INITIAL_PRESET.milestones);
  const [iteration, setIteration] = useState<number>(INITIAL_PRESET.champion.iteration);
  const [isTraining, setIsTraining] = useState(false);
  const [isBursting, setIsBursting] = useState(false);
  const [burstProgress, setBurstProgress] = useState<{ completed: number; total: number } | null>(null);
  const [workerBusy, setWorkerBusy] = useState(false);

  const workerRef = useRef<RLWorkerClient | null>(null);
  /** Bumped whenever the trainer's state is replaced; stale async replies compare against it. */
  const snapshotGenRef = useRef(0);
  const trainLoopTokenRef = useRef(0);
  const trainingRef = useRef(false);
  const bestReturnRef = useRef<number>(INITIAL_PRESET.champion.returnScore);
  const configRef = useLatestRef(config);
  const championRef = useLatestRef(champion);
  const iterationRef = useLatestRef(iteration);

  // Boot the worker with the initial preset; dispose it on unmount.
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
        if (!useBaselineRef.current && !milestoneViewRef.current) activeGenomeRef.current = snap.champion;
      } catch {
        // The preset is already in main-thread state; the worker recovers on its next call.
      }
    };
    void initWorker();
    return () => {
      cancelled = true;
      trainingRef.current = false;
      void client.dispose().catch(() => {});
      workerRef.current = null;
    };
  }, [useBaselineRef, milestoneViewRef, activeGenomeRef]);

  const applyWorkerSnapshot = useCallback(
    (snap: WorkerSnapshot, adoptImmediately: boolean) => {
      if (!snap.championStale && snap.champion.returnScore > bestReturnRef.current + RECORD_MARGIN) {
        bestReturnRef.current = snap.champion.returnScore;
        studioSfx.playNewRecord();
      }
      setChampion(snap.champion);
      setHistory(snap.history);
      setMilestones(snap.milestones);
      setIteration(snap.iteration);
      if (!canAdoptChampion()) return;
      if (adoptImmediately) {
        activeGenomeRef.current = snap.champion;
        pendingChampionRef.current = null;
      } else {
        // While Train Live runs, swap the new champion in at the next episode boundary.
        pendingChampionRef.current = snap.champion;
      }
    },
    [canAdoptChampion, activeGenomeRef, pendingChampionRef],
  );

  /** Stops any training loop and returns a new generation id; replies tagged with older ids are ignored. */
  const invalidate = useCallback((): number => {
    const gen = ++snapshotGenRef.current;
    ++trainLoopTokenRef.current;
    trainingRef.current = false;
    setIsTraining(false);
    setUseBaseline(false);
    setMilestoneView(null);
    pendingChampionRef.current = null;
    return gen;
  }, [setUseBaseline, setMilestoneView, pendingChampionRef]);

  /** Runs one worker request while showing the busy state; drops the reply if `gen` went stale. */
  const runWorkerTask = useCallback(
    async <T>(gen: number, task: (w: RLWorkerClient) => Promise<T>, onResult: (res: T) => void, onError?: (err: unknown) => void) => {
      const worker = workerRef.current;
      if (!worker) return;
      try {
        setWorkerBusy(true);
        const res = await task(worker);
        if (gen !== snapshotGenRef.current) return;
        onResult(res);
      } catch (err) {
        if (gen === snapshotGenRef.current) onError?.(err);
      } finally {
        if (gen === snapshotGenRef.current) setWorkerBusy(false);
      }
    },
    [],
  );

  const showPresetLocally = useCallback(
    (robot: RobotId3D) => {
      const preset = TRAINED_PRESETS_3D[robot];
      setConfig(buildConfigForPreset(robot, configRef.current));
      setChampion(preset.champion);
      setHistory(preset.history);
      setMilestones(preset.milestones);
      setIteration(preset.champion.iteration);
      bestReturnRef.current = preset.champion.returnScore;
      activeGenomeRef.current = preset.champion;
      return preset;
    },
    [setConfig, configRef, activeGenomeRef],
  );

  // Switching robot tab loads that robot's baked preset.
  const selectRobot = useCallback(
    async (nextRobot: RobotId3D) => {
      if (nextRobot === configRef.current.robot) return;
      const gen = invalidate();
      const preset = showPresetLocally(nextRobot);
      studioSfx.playPresetLoaded();
      showToast(`Loaded ${ROBOT_META_3D[nextRobot].name} Champion (${preset.champion.distance.toFixed(2)} m)`);
      await runWorkerTask(gen, (w) => w.loadPreset(preset), (res) => applyWorkerSnapshot(res.snapshot, true));
    },
    [configRef, invalidate, showPresetLocally, runWorkerTask, applyWorkerSnapshot, showToast],
  );

  const loadPreset = useCallback(async () => {
    exitShowModes();
    const gen = invalidate();
    const robot = configRef.current.robot;
    const preset = showPresetLocally(robot);
    resetAllEnvs();
    studioSfx.playPresetLoaded();
    showToast(`Loaded ${ROBOT_META_3D[robot].name} Champion`);
    await runWorkerTask(gen, (w) => w.loadPreset(preset), (res) => applyWorkerSnapshot(res.snapshot, true));
  }, [exitShowModes, invalidate, configRef, showPresetLocally, resetAllEnvs, runWorkerTask, applyWorkerSnapshot, showToast]);

  // Train Live: back-to-back iterations in the WebWorker (no main-thread jank).
  const toggleTrainLive = useCallback(() => {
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
          if (snapshotGenRef.current !== startGen) break;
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
  }, [pendingChampionRef, canAdoptChampion, activeGenomeRef, exitShowModes, setUseBaseline, setMilestoneView, applyWorkerSnapshot, showToast]);

  const turboBurst = useCallback(async () => {
    const worker = workerRef.current;
    if (!worker || isBursting) return;
    const burstGen = snapshotGenRef.current;
    if (trainingRef.current) {
      trainingRef.current = false;
      ++trainLoopTokenRef.current;
      setIsTraining(false);
    }
    setIsBursting(true);
    setBurstProgress({ completed: 0, total: BURST_ITERATIONS });
    setUseBaseline(false);
    setMilestoneView(null);
    try {
      const res = await worker.stepBurst(BURST_ITERATIONS, (progress) => {
        if (burstGen !== snapshotGenRef.current) return;
        setBurstProgress({ completed: progress.completed, total: progress.total });
        setIteration(progress.stats.iteration);
      });
      if (burstGen !== snapshotGenRef.current) return;
      applyWorkerSnapshot(res.snapshot, true);
      showToast(`+${BURST_ITERATIONS} Iterations complete · Best ${res.snapshot.champion.distance.toFixed(2)} m`);
    } catch (err) {
      if (burstGen === snapshotGenRef.current) showToast(`Burst error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsBursting(false);
      setBurstProgress(null);
    }
  }, [isBursting, setUseBaseline, setMilestoneView, applyWorkerSnapshot, showToast]);

  const resetTraining = useCallback(async () => {
    const gen = invalidate();
    await runWorkerTask(
      gen,
      (w) => w.reset(configRef.current),
      (res) => {
        bestReturnRef.current = -Infinity;
        applyWorkerSnapshot(res.snapshot, true);
        resetAllEnvs();
        showToast('Reset RL trainer to fresh Xavier policy');
      },
      (err) => showToast(`Reset error: ${err instanceof Error ? err.message : String(err)}`),
    );
  }, [invalidate, runWorkerTask, configRef, applyWorkerSnapshot, resetAllEnvs, showToast]);

  const patchConfig = useCallback(
    (patch: Partial<RL3DConfig>) => {
      if (patch.terrain !== undefined || patch.gravity !== undefined || patch.episodeSeconds !== undefined) {
        bestReturnRef.current = -Infinity;
      }
      setConfig((prev) => ({ ...prev, ...patch }));
      void workerRef.current?.updateConfig(patch).catch(() => {});
    },
    [setConfig],
  );

  const importPolicyText = useCallback(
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
      const gen = invalidate();
      setConfig(merged);
      bestReturnRef.current = -Infinity;

      if (workerRef.current) {
        let ok = false;
        await runWorkerTask(
          gen,
          async (w) => {
            await w.updateConfig(merged);
            return w.injectPolicy(genome.weights, genome.obsMean, genome.obsStd);
          },
          (res) => {
            applyWorkerSnapshot(res.snapshot, true);
            ok = true;
          },
          (err) => showToast(`Import failed: ${err instanceof Error ? err.message : String(err)}`),
        );
        if (!ok) return;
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
    [configRef, exitShowModes, invalidate, setConfig, runWorkerTask, applyWorkerSnapshot, activeGenomeRef, resetAllEnvs, showToast],
  );

  return {
    champion,
    championRef,
    history,
    milestones,
    iteration,
    iterationRef,
    isTraining,
    isBursting,
    burstProgress,
    workerBusy,
    selectRobot,
    loadPreset,
    toggleTrainLive,
    turboBurst,
    resetTraining,
    patchConfig,
    importPolicyText,
  };
}
