import '@testing-library/jest-dom/vitest';
import { Profiler } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ROBOT_META_3D, type GeomVisualSpec, type RL3DConfig, type SimFrame3D } from '../../types/rl3d';
import { TRAINED_PRESETS_3D } from '../../rl';

const fireBallSpy = vi.fn();
const setSpringTugSpy = vi.fn();
const loadPresetSpy = vi.fn();

function makeFakeFrame(robot: RL3DConfig['robot']): SimFrame3D {
  const meta = ROBOT_META_3D[robot];
  return {
    time: 0.32,
    step: 20,
    alive: true,
    distance: 1.42,
    returnScore: 54.2,
    torsoPos: [1.42, 0, meta.nominalTorsoZ],
    torsoQuat: [1, 0, 0, 0],
    torsoVel: [1.85, 0, 0],
    comPos: [1.42, 0, meta.nominalTorsoZ],
    geomPositions: new Float32Array([0, 0, 0, 1.42, 0, meta.nominalTorsoZ]),
    geomQuaternions: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]),
    contactForces: [],
    footPositions: [
      [1.3, 0.2, 0.02],
      [1.3, -0.2, 0.02],
      [1.5, 0.2, 0.02],
      [1.5, -0.2, 0.02],
    ],
    actuatorTorques: new Array(meta.actDim).fill(0.4),
    observations: new Array(meta.obsDim).fill(0),
    nnHidden1: new Array(16).fill(0.2),
    nnHidden2: new Array(12).fill(-0.15),
    nnActions: new Array(meta.actDim).fill(0.25),
    ballPositions: [[-5, -1.5, -8]],
  };
}

const FAKE_SPECS: GeomVisualSpec[] = [
  { geomIndex: 0, name: 'floor', bodyName: 'world', shape: 'plane', size: [50, 50, 0.1], rgba: [0.1, 0.1, 0.1, 1], role: 'ground' },
  { geomIndex: 1, name: 'torso_geom', bodyName: 'torso', shape: 'box', size: [0.25, 0.15, 0.1], rgba: [0.3, 0.5, 0.7, 1], role: 'torso' },
];

vi.mock('../../sim', () => {
  class MockMujocoRobotEnv {
    static async create(config: RL3DConfig) {
      return new MockMujocoRobotEnv(config);
    }
    static async createAbortable(config: RL3DConfig, shouldAbort: () => boolean) {
      if (shouldAbort()) return null;
      return new MockMujocoRobotEnv(config);
    }
    readonly config: RL3DConfig;
    readonly isAlive = true;
    readonly time = 0.32;
    constructor(config: RL3DConfig) {
      this.config = config;
    }
    getGeomSpecs() {
      return FAKE_SPECS;
    }
    reset() {
      return new Array(ROBOT_META_3D[this.config.robot].obsDim).fill(0);
    }
    getCurrentFrame() {
      return makeFakeFrame(this.config.robot);
    }
    step() {
      return { frame: makeFakeFrame(this.config.robot), reward: 2.5, done: false };
    }
    fireBall(origin: [number, number, number], target: [number, number, number], speed?: number) {
      fireBallSpy(origin, target, speed);
    }
    setSpringTug(target: [number, number, number] | null) {
      setSpringTugSpy(target);
    }
    dispose() {}
  }

  class MockRLWorkerClient {
    private currentRobot: RL3DConfig['robot'] = 'quadruped3d';
    private makeSnapshot(robot: RL3DConfig['robot']) {
      const preset = TRAINED_PRESETS_3D[robot];
      return {
        config: { ...preset.config, robot, hiddenLayers: [16, 12] as [number, number] },
        iteration: preset.champion.iteration,
        layerSizes: preset.champion.layerSizes,
        paramCount: preset.champion.weights.length,
        championStale: false,
        sigma: 0.14,
        totalPhysicsSteps: 10000,
        champion: preset.champion,
        population: [preset.champion],
        history: preset.history,
        milestones: preset.milestones,
        obsStats: { count: 200, mean: [], std: [] },
      };
    }
    async init(config: RL3DConfig) {
      this.currentRobot = config.robot;
      return { snapshot: this.makeSnapshot(config.robot) };
    }
    async loadPreset(preset: (typeof TRAINED_PRESETS_3D)[keyof typeof TRAINED_PRESETS_3D]) {
      this.currentRobot = preset.robot;
      loadPresetSpy(preset.robot);
      return { snapshot: this.makeSnapshot(preset.robot) };
    }
    async updateConfig() {
      return { snapshot: this.makeSnapshot(this.currentRobot) };
    }
    async stepIteration() {
      const snap = this.makeSnapshot(this.currentRobot);
      return { stats: snap.history[snap.history.length - 1], snapshot: snap };
    }
    async stepBurst() {
      const snap = this.makeSnapshot(this.currentRobot);
      return { history: snap.history.slice(-5), snapshot: snap };
    }
    async injectPolicy() {
      return { snapshot: this.makeSnapshot(this.currentRobot) };
    }
    async reset() {
      return { snapshot: this.makeSnapshot(this.currentRobot) };
    }
    async dispose() {
      return { ok: true as const };
    }
  }

  return {
    CONTROL_DT: 0.016,
    PHYSICS_DT: 0.004,
    SUBSTEPS: 4,
    MujocoRobotEnv: MockMujocoRobotEnv,
    RLWorkerClient: MockRLWorkerClient,
  };
});

import App from '../../App';

describe('MuJoCo RL 3D Studio App', () => {
  beforeEach(() => {
    fireBallSpy.mockClear();
    setSpringTugSpy.mockClear();
    loadPresetSpy.mockClear();
  });

  afterEach(() => {
    cleanup();
  });

  it('mounts cleanly in jsdom without WebGL and shows all 3 robot tabs, stage, and telemetry', async () => {
    render(<App />);

    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('MuJoCo RL 3D');
    expect(screen.getByText('MuJoCo 4.1 WASM')).toBeInTheDocument();
    expect(screen.getByTestId('three-stage')).toBeInTheDocument();
    expect(screen.getByTestId('three-canvas')).toBeInTheDocument();
    expect(screen.getByTestId('policy-hud-canvas')).toBeInTheDocument();
    expect(screen.getByTestId('telemetry-chart')).toBeInTheDocument();

    expect(screen.getByTestId('robot-tab-quadruped3d')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('robot-tab-ant3d')).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByTestId('robot-tab-humanoid3d')).toHaveAttribute('aria-pressed', 'false');

    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('quadruped3d');
    });
  });

  it('switches robot tabs and loads the corresponding trained preset', async () => {
    render(<App />);

    fireEvent.click(screen.getByTestId('robot-tab-ant3d'));
    expect(screen.getByTestId('robot-tab-ant3d')).toHaveAttribute('aria-pressed', 'true');
    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('ant3d');
    });

    fireEvent.click(screen.getByTestId('robot-tab-humanoid3d'));
    expect(screen.getByTestId('robot-tab-humanoid3d')).toHaveAttribute('aria-pressed', 'true');
    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('humanoid3d');
    });
    // Wait for workerBusy state settle
    await waitFor(() => {
      expect(screen.getByTestId('btn-turbo-burst')).not.toBeDisabled();
    });
  });

  it('toggles Gen 1 vs Champion baseline badge and triggers Fire Ball perturbation', async () => {
    render(<App />);

    // Wait for mock env mount
    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('quadruped3d');
    });

    const toggleBaseline = screen.getByTestId('btn-toggle-baseline');
    expect(screen.getByTestId('hud-policy-badge')).toHaveTextContent(/Trained Champion/i);

    fireEvent.click(toggleBaseline);
    expect(toggleBaseline).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('hud-policy-badge')).toHaveTextContent(/Gen 1 Baseline/i);

    fireEvent.click(toggleBaseline);
    expect(toggleBaseline).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByTestId('hud-policy-badge')).toHaveTextContent(/Trained Champion/i);

    fireEvent.click(screen.getByTestId('btn-fire-ball'));
    expect(fireBallSpy).toHaveBeenCalledTimes(1);
  });

  it('toggles Creator Studio aspects, Brain HUD visibility, and SFX mute state', async () => {
    render(<App />);

    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('quadruped3d');
    });

    // SFX starts muted by default
    const sfxBtn = screen.getByTestId('btn-sound-toggle');
    expect(sfxBtn).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(sfxBtn);
    expect(sfxBtn).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(sfxBtn);
    expect(sfxBtn).toHaveAttribute('aria-pressed', 'false');

    // Creator Studio aspect switching
    const reelsBtn = screen.getByTestId('aspect-reels-9-16');
    fireEvent.click(reelsBtn);
    expect(reelsBtn).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('three-stage').className).toContain('aspect-[9/16]');

    const ytBtn = screen.getByTestId('aspect-youtube-16-9');
    fireEvent.click(ytBtn);
    expect(ytBtn).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('three-stage').className).toContain('aspect-video');

    // Toggle Brain HUD off & back on
    const brainToggle = screen.getByTestId('toggle-brain');
    expect(screen.getByTestId('policy-hud-canvas')).toBeInTheDocument();
    fireEvent.click(brainToggle);
    expect(screen.queryByTestId('policy-hud-canvas')).not.toBeInTheDocument();
    fireEvent.click(brainToggle);
    expect(screen.getByTestId('policy-hud-canvas')).toBeInTheDocument();
  });

  it('keeps the HUD populated via direct DOM writes with zero React commits during live playback', async () => {
    let commits = 0;
    render(
      <Profiler id="app" onRender={() => (commits += 1)}>
        <App />
      </Profiler>,
    );
    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('quadruped3d');
    });
    await waitFor(() => {
      expect(screen.getByTestId('hud-distance')).toHaveTextContent('1.42 m');
    });
    expect(screen.getByTestId('hud-speed')).toHaveTextContent(/\d+\.\d{2} m\/s/);
    expect(screen.getByTestId('hud-return')).toHaveTextContent(/\d+\.\d/);
    expect(screen.getByTestId('hud-iteration')).toHaveTextContent(
      `#${TRAINED_PRESETS_3D.quadruped3d.champion.iteration}`,
    );

    const settled = commits;
    await act(async () => {
      await new Promise((r) => setTimeout(r, 400));
    });
    expect(commits).toBe(settled);
  });

  it('toggles the Evolution Story reel and the 3-Algo Race leaderboard', async () => {
    render(<App />);
    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('quadruped3d');
    });

    const story = screen.getByTestId('btn-evolution-story');
    expect(story).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(story);
    expect(story).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('hud-policy-badge')).toHaveTextContent(/Evolution Story/i);

    const arena = screen.getByTestId('btn-algo-arena');
    fireEvent.click(arena);
    expect(arena).toHaveAttribute('aria-pressed', 'true');
    expect(story).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByTestId('hud-policy-badge')).toHaveTextContent(/3-Algo Race/i);
    const board = screen.getByTestId('algo-leaderboard');
    await waitFor(() => {
      expect(screen.getByTestId('algo-leaderboard-row-1')).toHaveTextContent(/1st/);
    });
    expect(board).toHaveTextContent(/ARS V2-t/);
    expect(board).toHaveTextContent(/Sep-CMA-ES/);
    expect(board).toHaveTextContent(/OpenAI ES/);
    expect(screen.getByTestId('algo-leaderboard-row-3')).toHaveTextContent(/3rd .* m/);

    fireEvent.click(arena);
    expect(arena).toHaveAttribute('aria-pressed', 'false');
    expect(screen.queryByTestId('algo-leaderboard')).not.toBeInTheDocument();
    expect(screen.getByTestId('hud-policy-badge')).toHaveTextContent(/Trained Champion/i);

    // Picking the Gen 1 baseline leaves any show mode.
    fireEvent.click(story);
    fireEvent.click(screen.getByTestId('btn-toggle-baseline'));
    expect(story).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByTestId('hud-policy-badge')).toHaveTextContent(/Gen 1 Baseline/i);
  });

  it('offers ramps / slalom terrains, gravity presets and slow-mo playback pills', async () => {
    render(<App />);
    await waitFor(() => {
      expect(loadPresetSpy).toHaveBeenCalledWith('quadruped3d');
    });

    const terrain = screen.getByTestId('select-terrain') as HTMLSelectElement;
    expect(Array.from(terrain.options).map((o) => o.value)).toEqual(['flat', 'bumps', 'blocks', 'ramps', 'slalom']);
    fireEvent.change(terrain, { target: { value: 'slalom' } });
    expect(terrain.value).toBe('slalom');

    expect(screen.getByTestId('gravity-preset-earth')).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(screen.getByTestId('gravity-preset-moon'));
    expect(screen.getByTestId('gravity-preset-moon')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('gravity-preset-earth')).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(screen.getByTestId('gravity-preset-heavy'));
    expect(screen.getByTestId('gravity-preset-heavy')).toHaveAttribute('aria-pressed', 'true');

    expect(screen.getByTestId('speed-1')).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(screen.getByTestId('speed-0.5'));
    expect(screen.getByTestId('speed-0.5')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('speed-0.5')).toHaveTextContent('0.5x Slow-Mo');
    fireEvent.click(screen.getByTestId('speed-1.5'));
    expect(screen.getByTestId('speed-1.5')).toHaveAttribute('aria-pressed', 'true');
  });
});
