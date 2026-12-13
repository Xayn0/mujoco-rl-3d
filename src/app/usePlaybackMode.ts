import { useCallback, useRef, useState, type RefObject } from 'react';
import type { ArenaLaneView, EvolutionStoryRuntime } from '../rl';
import type { MujocoRobotEnv } from '../sim';
import type { PolicyGenome3D } from '../types/rl3d';
import { useLatestRef } from '../hooks/useLatestRef';

/** Runtime state of one extra arena lane: its own MujocoRobotEnv + policy + interpolation frames. */
export interface ArenaLaneRuntime extends ArenaLaneView {
  env: MujocoRobotEnv;
  genome: PolicyGenome3D;
  obs: number[];
}

export interface MilestoneView {
  genome: PolicyGenome3D;
  label: string;
}

/**
 * Which policy the live simulation plays, shared by the simulation loop and the trainer.
 *
 * React state drives the UI (badge, pressed buttons); the refs are what the 60 Hz loop and async
 * worker callbacks read, so they never act on a stale render.
 */
export interface PlaybackMode {
  useBaseline: boolean;
  setUseBaseline: (v: boolean) => void;
  milestoneView: MilestoneView | null;
  setMilestoneView: (v: MilestoneView | null) => void;
  storyActive: boolean;
  setStoryActive: (v: boolean) => void;
  arenaActive: boolean;
  setArenaActive: (v: boolean) => void;

  /** Genome the main env is currently stepping. */
  activeGenomeRef: RefObject<PolicyGenome3D>;
  /** Freshly trained champion waiting for the next episode boundary. */
  pendingChampionRef: RefObject<PolicyGenome3D | null>;
  useBaselineRef: RefObject<boolean>;
  milestoneViewRef: RefObject<MilestoneView | null>;
  storyRef: RefObject<EvolutionStoryRuntime | null>;
  arenaLanesRef: RefObject<ArenaLaneRuntime[] | null>;

  /** Only the plain champion view may hot-swap in a freshly trained champion. */
  canAdoptChampion: () => boolean;
  /** Leaves Evolution Story / 3-algorithm arena so a manual policy choice takes over the main env. */
  exitShowModes: () => void;
}

export function usePlaybackMode(initialGenome: PolicyGenome3D): PlaybackMode {
  const [useBaseline, setUseBaseline] = useState(false);
  const [milestoneView, setMilestoneView] = useState<MilestoneView | null>(null);
  const [storyActive, setStoryActive] = useState(false);
  const [arenaActive, setArenaActive] = useState(false);

  const activeGenomeRef = useRef<PolicyGenome3D>(initialGenome);
  const pendingChampionRef = useRef<PolicyGenome3D | null>(null);
  const storyRef = useRef<EvolutionStoryRuntime | null>(null);
  const arenaLanesRef = useRef<ArenaLaneRuntime[] | null>(null);
  const useBaselineRef = useLatestRef(useBaseline);
  const milestoneViewRef = useLatestRef(milestoneView);

  const canAdoptChampion = useCallback(
    () => !useBaselineRef.current && !milestoneViewRef.current && !storyRef.current && !arenaLanesRef.current,
    [useBaselineRef, milestoneViewRef],
  );

  const exitShowModes = useCallback(() => {
    storyRef.current = null;
    arenaLanesRef.current = null;
    setStoryActive(false);
    setArenaActive(false);
  }, []);

  return {
    useBaseline,
    setUseBaseline,
    milestoneView,
    setMilestoneView,
    storyActive,
    setStoryActive,
    arenaActive,
    setArenaActive,
    activeGenomeRef,
    pendingChampionRef,
    useBaselineRef,
    milestoneViewRef,
    storyRef,
    arenaLanesRef,
    canAdoptChampion,
    exitShowModes,
  };
}
