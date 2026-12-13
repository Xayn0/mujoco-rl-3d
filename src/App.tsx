import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  DEFAULT_CREATOR_CONFIG_3D,
  ROBOT_META_3D,
  type CameraMode3D,
  type CreatorConfig3D,
  type PerturbTool3D,
  type PolicyGenome3D,
  type RL3DConfig,
} from './types/rl3d';
import { TRAINED_PRESETS_3D, exportPolicyJson, getPolicyLayerSizes } from './rl';
import { studioSfx } from './audio/sfx';
import { INITIAL_CONFIG, INITIAL_PRESET } from './app/presetConfig';
import { useLiveSimulation } from './app/useLiveSimulation';
import { usePlaybackMode } from './app/usePlaybackMode';
import { useToast } from './app/useToast';
import { useTrainer } from './app/useTrainer';
import { ThreeSceneCanvas, type StageApi } from './components/ThreeSceneCanvas';
import { PolicyHudCanvas } from './components/PolicyHudCanvas';
import { TelemetryChart } from './components/TelemetryChart';
import { ControlPanel } from './components/ControlPanel';
import { CreatorBar, deliverExportBlob } from './components/CreatorBar';
import { StudioHeader } from './components/StudioHeader';
import type { PolicyBadge } from './components/stage/StageHud';

type Vec3 = [number, number, number];

/** Launch speed of fired balls (m/s). */
const BALL_SPEED = 13.5;

export function App() {
  const [config, setConfig] = useState<RL3DConfig>(INITIAL_CONFIG);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [cameraMode, setCameraMode] = useState<CameraMode3D>('chase');
  const [perturbTool, setPerturbTool] = useState<PerturbTool3D>('cannon');
  const [creatorConfig, setCreatorConfig] = useState<CreatorConfig3D>(DEFAULT_CREATOR_CONFIG_3D);
  const [muted, setMuted] = useState(true);
  const [shockwaveTrigger, setShockwaveTrigger] = useState(0);
  const stageApiRef = useRef<StageApi | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const { toast, showToast } = useToast();
  const mode = usePlaybackMode(INITIAL_PRESET.champion);
  const sim = useLiveSimulation(config, playbackSpeed, mode, showToast);
  const trainer = useTrainer(config, setConfig, mode, sim.resetAllEnvs, showToast);

  const { useBaseline, milestoneView, storyActive, arenaActive, activeGenomeRef, pendingChampionRef } = mode;
  const { exitShowModes, canAdoptChampion, setUseBaseline, setMilestoneView, setStoryActive, setArenaActive } = mode;
  const { storyRef, arenaLanesRef, useBaselineRef } = mode;
  const { resetAllEnvs, envRef, frameRef } = sim;
  const { champion, championRef, iteration, iterationRef, isTraining } = trainer;

  useEffect(() => () => studioSfx.dispose(), []);

  const handleToggleBaseline = useCallback(() => {
    exitShowModes();
    const next = !useBaselineRef.current;
    setUseBaseline(next);
    setMilestoneView(null);
    pendingChampionRef.current = null;
    activeGenomeRef.current = next ? TRAINED_PRESETS_3D[config.robot].baseline : champion;
    resetAllEnvs();
    showToast(next ? 'Comparing Gen 1 Baseline (Untrained)' : 'Restored Champion Policy');
  }, [config.robot, champion, exitShowModes, useBaselineRef, setUseBaseline, setMilestoneView, pendingChampionRef, activeGenomeRef, resetAllEnvs, showToast]);

  const handleSelectMilestone = useCallback(
    (genome: PolicyGenome3D, label: string) => {
      exitShowModes();
      setUseBaseline(false);
      setMilestoneView(genome.id === champion.id ? null : { genome, label });
      pendingChampionRef.current = null;
      activeGenomeRef.current = genome;
      resetAllEnvs();
      showToast(`Playing ${label} (${genome.distance.toFixed(2)} m)`);
    },
    [champion.id, exitShowModes, setUseBaseline, setMilestoneView, pendingChampionRef, activeGenomeRef, resetAllEnvs, showToast],
  );

  const handleResetEpisode = useCallback(() => {
    if (!envRef.current) return;
    if (pendingChampionRef.current && canAdoptChampion()) {
      activeGenomeRef.current = pendingChampionRef.current;
      pendingChampionRef.current = null;
    }
    if (storyRef.current) storyRef.current.elapsed = 0;
    resetAllEnvs();
  }, [envRef, pendingChampionRef, canAdoptChampion, activeGenomeRef, storyRef, resetAllEnvs]);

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
  }, [storyActive, storyRef, arenaLanesRef, activeGenomeRef, championRef, setStoryActive, setArenaActive, setUseBaseline, setMilestoneView, resetAllEnvs, showToast]);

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
  }, [arenaActive, storyRef, arenaLanesRef, activeGenomeRef, championRef, setStoryActive, setArenaActive, setUseBaseline, setMilestoneView, resetAllEnvs, showToast]);

  const handleFireBall = useCallback(
    (origin: Vec3, target: Vec3) => {
      envRef.current?.fireBall(origin, target, BALL_SPEED);
      setShockwaveTrigger((c) => c + 1);
      studioSfx.playCannonFire();
    },
    [envRef],
  );

  /** Fires from the front-left or front-right of the robot at its torso. */
  const handleQuickFireBall = useCallback(() => {
    const f = frameRef.current;
    const tx = f ? f.torsoPos[0] : 0;
    const ty = f ? f.torsoPos[1] : 0;
    const tz = f ? f.torsoPos[2] : ROBOT_META_3D[config.robot].nominalTorsoZ;
    const side = Math.random() > 0.5 ? 1 : -1;
    handleFireBall([tx + 1.9, ty + side * 2.1, Math.max(0.55, tz + 0.55)], [tx + 0.2, ty, tz]);
  }, [frameRef, config.robot, handleFireBall]);

  const handleSpringTug = useCallback(
    (target: Vec3 | null) => {
      envRef.current?.setSpringTug(target);
      if (target) studioSfx.playTugPulse();
    },
    [envRef],
  );

  const handleToggleSound = useCallback(() => {
    const nextMuted = studioSfx.toggleMuted();
    setMuted(nextMuted);
    if (!nextMuted) studioSfx.playPresetLoaded();
  }, []);

  const handleExportPolicy = useCallback(() => {
    const json = exportPolicyJson(activeGenomeRef.current, config);
    const blob = new Blob([json], { type: 'application/json' });
    const filename = `mujoco-rl3d-${config.robot}-iter${iterationRef.current}.json`;
    void deliverExportBlob(blob, filename, 'application/json', showToast);
  }, [activeGenomeRef, config, iterationRef, showToast]);

  const captureFramePng = useCallback(() => stageApiRef.current?.captureFramePng() ?? Promise.resolve(null), []);

  const policyBadge = useMemo((): PolicyBadge => {
    if (storyActive) return { label: 'Evolution Story · Fall → Learn → Sprint', tone: 'story' };
    if (arenaActive) return { label: '3-Algo Race · Live MuJoCo', tone: 'arena' };
    if (useBaseline) return { label: 'Gen 1 Baseline (Untrained)', tone: 'baseline' };
    if (milestoneView) return { label: `Milestone · ${milestoneView.label}`, tone: 'milestone' };
    if (isTraining) return { label: `Live RL · Iter #${iteration}`, tone: 'training' };
    return { label: `Trained Champion · ${champion.distance.toFixed(2)} m`, tone: 'champion' };
  }, [storyActive, arenaActive, useBaseline, milestoneView, isTraining, iteration, champion.distance]);

  // The champion dependency re-reads the active genome's layer sizes after every adoption.
  const activeLayerSizes = useMemo(() => {
    const active = activeGenomeRef.current;
    return active?.layerSizes?.length === 4 ? active.layerSizes : getPolicyLayerSizes(config.robot, config.hiddenLayers);
  }, [activeGenomeRef, config.robot, config.hiddenLayers, champion]);

  const activeGenomeId = useBaseline
    ? TRAINED_PRESETS_3D[config.robot].baseline.id
    : milestoneView
      ? milestoneView.genome.id
      : champion.id;

  return (
    <div className="min-h-screen w-full max-w-full overflow-x-hidden bg-[#060913] text-slate-100">
      <StudioHeader
        robot={config.robot}
        onSelectRobot={(r) => void trainer.selectRobot(r)}
        muted={muted}
        onToggleSound={handleToggleSound}
      />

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

        <ThreeSceneCanvas
          robot={config.robot}
          geomSpecs={sim.geomSpecs}
          frameRef={frameRef}
          prevFrameRef={sim.prevFrameRef}
          interpAlphaRef={sim.interpAlphaRef}
          canvasRef={canvasRef}
          iterationRef={iterationRef}
          stageApiRef={stageApiRef}
          onSimTick={sim.handleSimTick}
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

        <CreatorBar
          robot={config.robot}
          config={creatorConfig}
          canvasRef={canvasRef}
          captureFramePng={captureFramePng}
          onChange={(patch) => setCreatorConfig((prev) => ({ ...prev, ...patch }))}
          onStatusToast={showToast}
        />

        <ControlPanel
          config={config}
          isTraining={isTraining}
          isBursting={trainer.isBursting}
          burstProgress={trainer.burstProgress}
          useBaseline={useBaseline}
          workerBusy={trainer.workerBusy}
          storyActive={storyActive}
          arenaActive={arenaActive}
          playbackSpeed={playbackSpeed}
          onToggleStory={handleToggleStory}
          onToggleArena={handleToggleArena}
          onPlaybackSpeedChange={setPlaybackSpeed}
          onLoadPreset={() => void trainer.loadPreset()}
          onToggleBaseline={handleToggleBaseline}
          onToggleTrainLive={trainer.toggleTrainLive}
          onTurboBurst={() => void trainer.turboBurst()}
          onResetEpisode={handleResetEpisode}
          onResetTraining={() => void trainer.resetTraining()}
          onConfigPatch={trainer.patchConfig}
          onExportPolicy={handleExportPolicy}
          onImportPolicyText={(txt) => void trainer.importPolicyText(txt)}
        />

        <section className={`grid grid-cols-1 gap-4 ${creatorConfig.showBrainHud ? 'lg:grid-cols-12' : ''}`}>
          <div className={creatorConfig.showBrainHud ? 'lg:col-span-7' : ''}>
            <TelemetryChart
              history={trainer.history}
              milestones={trainer.milestones}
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
