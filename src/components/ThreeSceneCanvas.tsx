import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react';
import { Sparkles } from 'lucide-react';
import type {
  CameraMode3D,
  CreatorConfig3D,
  GeomVisualSpec,
  PerturbTool3D,
  RobotId3D,
  SimFrame3D,
} from '../types/rl3d';
import { ALGO_ARENA_LANES, type ArenaLaneView } from '../rl/algoArena';
import type { EvolutionStoryRuntime } from '../rl/evolutionStory';
import { useLatestRef } from '../hooks/useLatestRef';
import { HUD_INTERVAL_MS } from './stage/constants';
import { writeHud, writeLeaderboard, type HudEls, type LeaderboardRowEls } from './stage/hud';
import { createStageEngine, type StageApi, type StageEngine, type StageLiveState } from './stage/stageEngine';
import { StageHud, type PolicyBadge } from './stage/StageHud';
import { StageToolbar } from './stage/StageToolbar';

export type { StageApi } from './stage/stageEngine';

export interface ThreeSceneCanvasProps {
  robot: RobotId3D;
  geomSpecs: GeomVisualSpec[];
  /** Latest physics frame (curr). */
  frameRef: RefObject<SimFrame3D | null>;
  /** Physics frame one control step before `frameRef` (prev) for render interpolation. */
  prevFrameRef: RefObject<SimFrame3D | null>;
  /** accumulator / CONTROL_DT in [0, 1]: blend factor between prev and curr. */
  interpAlphaRef: RefObject<number>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  iterationRef: RefObject<number>;
  stageApiRef: RefObject<StageApi | null>;
  /** Advances physics; called exactly once per animation frame right before the scene is rendered. */
  onSimTick: (frameDtSeconds: number) => void;
  storyRef: RefObject<EvolutionStoryRuntime | null>;
  arenaActive: boolean;
  arenaLanesRef: RefObject<ArenaLaneView[] | null>;
  cameraMode: CameraMode3D;
  onCameraModeChange: (mode: CameraMode3D) => void;
  perturbTool: PerturbTool3D;
  onPerturbToolChange: (tool: PerturbTool3D) => void;
  creatorConfig: CreatorConfig3D;
  policyBadge: PolicyBadge;
  isTraining: boolean;
  shockwaveTrigger: number;
  onFireBall: (origin: [number, number, number], target: [number, number, number]) => void;
  onQuickFireBall: () => void;
  onSpringTug: (target: [number, number, number] | null) => void;
}

const ASPECT_STAGE_CLASSES: Record<CreatorConfig3D['aspect'], string> = {
  studio: 'w-full min-h-[420px] sm:min-h-[500px] lg:min-h-[540px]',
  'reels-9-16': 'w-full max-w-[360px] aspect-[9/16] mx-auto',
  'youtube-16-9': 'w-full aspect-video',
  'square-1-1': 'w-full max-w-[540px] aspect-square mx-auto',
};

/**
 * 3D view of the live MuJoCo simulation. Owns the single requestAnimationFrame loop:
 * physics tick (onSimTick) -> HUD DOM write (~15 Hz) -> interpolated scene update -> render.
 * Without WebGL the loop keeps ticking physics and the HUD.
 */
export function ThreeSceneCanvas({
  robot,
  geomSpecs,
  frameRef,
  prevFrameRef,
  interpAlphaRef,
  canvasRef,
  iterationRef,
  stageApiRef,
  onSimTick,
  storyRef,
  arenaActive,
  arenaLanesRef,
  cameraMode,
  onCameraModeChange,
  perturbTool,
  onPerturbToolChange,
  creatorConfig,
  policyBadge,
  isTraining,
  shockwaveTrigger,
  onFireBall,
  onQuickFireBall,
  onSpringTug,
}: ThreeSceneCanvasProps) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<StageEngine | null>(null);
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  const hudEls = useRef<HudEls>({ distance: null, speed: null, returnScore: null, iteration: null, status: null });
  const leaderRows = useRef<LeaderboardRowEls[]>(ALGO_ARENA_LANES.map(() => ({ row: null, label: null, distance: null })));

  const live = useLatestRef<StageLiveState>({
    robot,
    cameraMode,
    perturbTool,
    creatorConfig,
    arenaActive,
    onFireBall,
    onSpringTug,
  });
  const onSimTickRef = useLatestRef(onSimTick);

  // Populate HUD readouts synchronously on mount so they are never empty.
  useLayoutEffect(() => {
    writeHud(hudEls.current, frameRef.current, iterationRef.current ?? 0);
  }, [frameRef, iterationRef]);

  useLayoutEffect(() => {
    if (arenaActive) writeLeaderboard(leaderRows.current, frameRef.current, arenaLanesRef.current);
  }, [arenaActive, frameRef, arenaLanesRef]);

  // Ring marker under the robot whenever a ball is fired from the toolbar or a canvas click.
  const prevShockTriggerRef = useRef(shockwaveTrigger);
  useEffect(() => {
    if (shockwaveTrigger === prevShockTriggerRef.current) return;
    prevShockTriggerRef.current = shockwaveTrigger;
    const f = frameRef.current;
    if (f) engineRef.current?.triggerShockwave(f.torsoPos[0], f.torsoPos[1]);
  }, [shockwaveTrigger, frameRef]);

  // Mount the Three.js stage once and run the single sim + render loop.
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = stageRef.current;
    if (!canvas || !container) return;

    let rafId = 0;
    let lastTs = performance.now();
    let lastHudTs = -Infinity;

    const tickSimAndHud = (ts: number): number => {
      const rawDt = Math.max(0, (ts - lastTs) / 1000);
      lastTs = ts;
      onSimTickRef.current(rawDt);
      if (ts - lastHudTs >= HUD_INTERVAL_MS) {
        lastHudTs = ts;
        writeHud(hudEls.current, frameRef.current, iterationRef.current ?? 0);
        if (live.current.arenaActive) writeLeaderboard(leaderRows.current, frameRef.current, arenaLanesRef.current);
      }
      return Math.min(0.05, Math.max(0.001, rawDt));
    };

    const engine = createStageEngine(canvas, container, {
      live,
      frameRef,
      prevFrameRef,
      interpAlphaRef,
      storyRef,
      arenaLanesRef,
    });

    if (!engine) {
      // Headless / no-WebGL: keep physics + HUD alive on the same single RAF loop.
      setWebglUnavailable(true);
      stageApiRef.current = { captureFramePng: () => Promise.resolve(null), renderNow: () => {} };
      const headlessLoop = (ts: number) => {
        rafId = requestAnimationFrame(headlessLoop);
        tickSimAndHud(ts);
      };
      rafId = requestAnimationFrame(headlessLoop);
      return () => {
        cancelAnimationFrame(rafId);
        stageApiRef.current = null;
      };
    }

    setWebglUnavailable(false);
    engineRef.current = engine;
    const animate = (ts: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = tickSimAndHud(ts);
      engine.update(dt, ts / 1000);
      engine.render();
    };
    rafId = requestAnimationFrame(animate);
    stageApiRef.current = engine.api;

    return () => {
      cancelAnimationFrame(rafId);
      stageApiRef.current = null;
      engine.dispose();
      engineRef.current = null;
    };
  }, [canvasRef, frameRef, prevFrameRef, interpAlphaRef, iterationRef, stageApiRef, storyRef, arenaLanesRef, live, onSimTickRef]);

  // Rebuild the main robot / terrain meshes whenever the compiled MuJoCo model changes.
  useEffect(() => {
    engineRef.current?.setRobotGeoms(geomSpecs, live.current.robot);
  }, [geomSpecs, live]);

  // Arena side-lane robots (ARS + OpenAI-ES), tinted and offset to their lanes.
  useEffect(() => {
    const robotId = live.current.robot;
    engineRef.current?.setArenaLanes(arenaActive, geomSpecs, robotId);
    return () => engineRef.current?.setArenaLanes(false, geomSpecs, robotId);
  }, [arenaActive, geomSpecs, live]);

  return (
    <div
      ref={stageRef}
      data-testid="three-stage"
      className={`relative overflow-hidden rounded-2xl border border-cyan-500/20 bg-[#060913] shadow-[0_20px_50px_-20px_rgba(0,0,0,0.9)] select-none ${ASPECT_STAGE_CLASSES[creatorConfig.aspect]}`}
    >
      <canvas
        ref={canvasRef}
        data-testid="three-canvas"
        className={`block h-full w-full ${perturbTool === 'cannon' ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}`}
      />

      {webglUnavailable && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 bg-[#060913]/90 p-6 text-center">
          <Sparkles className="h-7 w-7 text-cyan-400" />
          <p className="text-sm font-semibold text-slate-200">3D view unavailable (no WebGL)</p>
          <p className="max-w-sm text-xs text-slate-400">
            MuJoCo physics and the policy telemetry keep running below.
          </p>
        </div>
      )}

      <StageHud
        robot={robot}
        policyBadge={policyBadge}
        isTraining={isTraining}
        arenaActive={arenaActive}
        hudEls={hudEls}
        leaderRows={leaderRows}
      />

      <StageToolbar
        cameraMode={cameraMode}
        onCameraModeChange={onCameraModeChange}
        perturbTool={perturbTool}
        onPerturbToolChange={onPerturbToolChange}
        onQuickFireBall={onQuickFireBall}
        watermark={creatorConfig.watermark}
      />
    </div>
  );
}
