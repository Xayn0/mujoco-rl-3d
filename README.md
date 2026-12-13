# MuJoCo RL 3D

Gradient-free policy search (ARS, Sep-CMA-ES, OpenAI-ES) for 3D legged robots, simulated with the official MuJoCo 4.1 WebAssembly build and rendered with Three.js, entirely in the browser.

**Live demo:** <https://xayn0.github.io/mujoco-rl-3d/> (desktop Chrome / Edge / Firefox; needs WebGL and about 6 MB of WASM)

![Trained Spot-X quadruped walking in the live MuJoCo simulation, with contact forces, centre-of-mass projection and support polygon overlays](docs/screenshots/quadruped.png)

| 3-algorithm race (same robot, three optimizers) | Training telemetry and live policy activations |
|---|---|
| ![ARS, Sep-CMA-ES and OpenAI-ES policies racing side by side](docs/screenshots/arena.png) | ![Return curve per iteration and the policy network's live activations](docs/screenshots/telemetry.png) |

## What it does

- Simulates three robots (8-DOF ant, 8-DOF quadruped, 10-DOF biped) in **real MuJoCo physics** (`@mujoco/mujoco` 4.1.0, compiled to WASM), built from MJCF generated at runtime for five terrains (flat, bumps, blocks, ramps, slalom) and adjustable gravity.
- Trains a small MLP policy with one of three **evolution strategies** inside a WebWorker that runs its own MuJoCo instance, so training never blocks the 3D view.
- Ships policies that were trained offline in the same environment (headless Node scripts) so every robot walks immediately; you can compare the untrained Gen-1 policy, intermediate milestones and the champion, or continue training live.
- Visualises the physics: ground-reaction-force vectors from `mj_contactForce`, the centre-of-mass projection against the support polygon of grounded feet, a CoM trail, and per-joint torque glow.
- Lets you perturb the robot: fire a dynamic ball (a real MuJoCo body) at it, or drag the torso with a spring-damper force.
- Imports / exports policies as JSON; captures PNG frames or WebM clips of the 3D view at several aspect ratios.

## How it works

### Environment

| Robot | Actuators | Observation dim | Policy parameters |
|---|---|---|---|
| Ant-3D | 8 (hip + ankle per leg) | 27 | 756 |
| Spot-X quadruped | 8 (hip + knee per leg) | 27 | 756 |
| Humanoid-3D | 10 (2-DOF hips, knees, ankles, arms) | 31 | 846 |

- **Control:** the policy acts every `CONTROL_DT = 16 ms` (4 MuJoCo steps of 4 ms, Newton solver); episodes last 8 s (500 control steps).
- **Observation** (`11 + 2 * actDim`): torso height error, torso quaternion, linear and angular velocity, joint angles relative to the rest pose, and scaled joint velocities, clipped to `[-10, 10]`.
- **Reward per step:** forward velocity (clipped to twice the robot's target speed) + `0.5 * uprightness` while alive − `0.2 |lateral offset|` − `0.4 (1 − uprightness)` − a small control-energy penalty.
- **Termination:** torso too low, tilted past a per-robot limit, or touching the ground.
- **Policy:** deterministic MLP `obs → 16 → 12 → actions`, `tanh` on every layer, Xavier-normal initialisation; actions in `[-1, 1]` map to the actuator control range.

### Algorithms

All three optimise the flattened policy weights `θ` from episode returns only (no gradients through the simulator). Each iteration also evaluates the current mean `θ`; the best genome ever evaluated is kept as the champion. Defaults: population 24, `σ = 0.14`, learning rate 0.06, elite fraction 0.35.

**ARS V2-t** (Mania, Guy & Recht, 2018), [`src/rl/algorithms/ars.ts`](src/rl/algorithms/ars.ts). Sample `N = 12` directions `δₖ ~ 𝒩(0, I)`, evaluate the antithetic pair `θ ± σδₖ`, keep the top `b` directions by `max(R₊, R₋)` and step

```
θ ← θ + α / (b · σ_R) · Σ_{k ∈ top-b} (R₊ₖ − R₋ₖ) δₖ        σ_R = std of the 2b elite returns
```

**Sep-CMA-ES** (Ros & Hansen, 2008), [`src/rl/algorithms/sepCmaEs.ts`](src/rl/algorithms/sepCmaEs.ts). CMA-ES restricted to a diagonal covariance `C = diag(c)`, so each generation costs `O(n)` instead of `O(n²)`. `λ = 24` samples `xₖ = m + σ_g √C ⊙ zₖ`, `μ = 12` log-weighted parents, cumulative step-size adaptation on `σ_g`, rank-one and rank-μ updates of `c` with learning rates scaled by `(n + 2) / 3`. Each effective per-coordinate step `σ_g √cᵢ` is clamped to `[0.01, 0.8]`.

**OpenAI-ES** (Salimans et al., 2017), [`src/rl/algorithms/openaiEs.ts`](src/rl/algorithms/openaiEs.ts). Antithetic sampling, centered-rank fitness shaping over all `2N` returns, weight decay, and an Adam step on

```
ĝ = 1 / (2Nσ) · Σₖ (r̂₊ₖ − r̂₋ₖ) εₖ − λ_L2 · θ
```

**Observation normalisation** (Welford, 1962), [`src/rl/policy.ts`](src/rl/policy.ts). Every rollout streams raw observations into a per-dimension online mean / variance estimator; policies see `clip((x − μ) / max(σ, 0.05), −8, 8)`. The statistics are frozen into each genome, so the viewer replays a policy exactly as it was evaluated during training.

### Determinism and tests

The training rollouts use a headless fast path (`stepHeadless`) that skips contact-force solves and render buffers. A test asserts it produces the same trajectory as the full `step()` used by the viewer to `1e-9`, for every robot. Baked champions are re-simulated in real MuJoCo in the test suite and must reproduce their stored distance and survival time.

## Benchmark

Every algorithm trained from scratch on each robot with `scripts/benchmark.ts`: 100 iterations (2,500 eight-second episodes) per run, seeds 1-3, the app's default hyper-parameters for all three methods (population 24, σ 0.14, learning rate 0.06), flat terrain. Measured on an Intel i7-10750H laptop CPU, Node 24, one thread; the 27 runs took 31.5 minutes. Values are mean ± std over the 3 seeds of the best policy found (forward distance in 8 s, and episode return). Every final policy was replayed in a fresh environment and reproduced its score exactly.

| Robot | ARS V2-t | Sep-CMA-ES | OpenAI-ES |
|---|---|---|---|
| Spot-X quadruped, distance | 7.64 ± 4.56 m | **12.31 ± 2.42 m** | 2.97 ± 0.45 m |
| Spot-X quadruped, return | 696 ± 281 | **973 ± 137** | 417 ± 31 |
| Ant-3D, distance | 13.86 ± 1.95 m | **15.04 ± 4.75 m** | 7.27 ± 1.09 m |
| Ant-3D, return | 1049 ± 136 | **1130 ± 263** | 644 ± 73 |
| Humanoid-3D, distance | **2.97 ± 2.14 m** | 2.14 ± 0.66 m | 0.70 ± 0.26 m |
| Humanoid-3D, return | **420 ± 124** | 362 ± 42 | 284 ± 13 |

Full table with the learning curve at iterations 1 / 25 / 50 / 100 and time per iteration: [`docs/benchmark/results.md`](docs/benchmark/results.md) (raw data in `results.json`).

What this shows, with the caveats in [Limitations](#limitations): with untuned shared defaults, Sep-CMA-ES learns the two quadrupeds fastest and most consistently, ARS is competitive but seed-sensitive (one quadruped seed stalled at 1.2 m), and OpenAI-ES improves steadily but slowly because its Adam step (learning rate 0.006 after scaling) is conservative at this budget. None of the methods gets the biped to walk far in 100 iterations. The in-app champions (quadruped 20.4 m, ant 13.4 m, humanoid 4.6 m) come from 150-iteration Sep-CMA-ES runs where the most robust checkpoint was selected (`scripts/train-mujoco-presets.ts`), so they are not directly comparable to this table.

## Architecture

```mermaid
flowchart LR
  subgraph Main["Main thread"]
    UI["React UI<br/>App + hooks"] -->|"actions, config"| Sim["useLiveSimulation<br/>MujocoRobotEnv (WASM)"]
    Sim -->|"SimFrame (poses, contacts)"| Stage["Three.js stage<br/>rigs, overlays, camera"]
    Stage -->|"rAF tick (fixed 16 ms steps)"| Sim
  end
  subgraph Worker["WebWorker"]
    Trainer["RL3DTrainer<br/>ARS / Sep-CMA-ES / OpenAI-ES"] -->|"genome"| Eval["evaluateGenomeHeadless<br/>own MujocoRobotEnv (WASM)"]
    Eval -->|"return, obs stats"| Trainer
  end
  UI <-->|"postMessage via RLWorkerClient<br/>(timeouts, crash recovery)"| Trainer
  Presets[("Baked presets<br/>src/rl/data/*.json")] --> UI
  Scripts["Node scripts<br/>bake + benchmark"] --> Presets
```

- One `requestAnimationFrame` loop drives everything: physics advances with a fixed-timestep accumulator, the HUD is written directly to the DOM at ~15 Hz, and the stage interpolates between the last two physics frames, so live playback causes no React re-renders.
- The worker client queues requests FIFO, times out hung workers, and transparently recreates and re-initialises a crashed worker.
- The same `RL3DTrainer` and `evaluateGenomeHeadless` run in the worker, in the Vitest suite and in the Node scripts.

## Tech stack

TypeScript (strict), React 19, Three.js, `@mujoco/mujoco` 4.1.0 (WASM), Vite 6, Tailwind CSS 4, Vitest, Playwright, ESLint. Capacitor 7 for the optional Android build.

## Run locally

```bash
npm ci
npm run dev          # http://localhost:5173
```

Production build: `npm run build && npm run preview`.

## Testing

```bash
npm run typecheck    # app + scripts
npm run lint
npm test             # Vitest: RL math, presets, MuJoCo env parity, worker client, UI
npm run build
npx playwright install chromium
npm run test:e2e     # real WebGL (SwiftShader) against the production build, 3 viewports
```

The Playwright suite fails on any page error or `console.error`, checks that the canvas actually renders, that the robot moves, and that a live WebWorker training burst increases the iteration counter.

### Reproducing the baked policies and the benchmark

```bash
npx vite-node scripts/benchmark.ts -- --iters=100 --seeds=1,2,3
npx vite-node scripts/train-mujoco-presets.ts      # rewrites src/rl/data/trained-presets.json
npx vite-node scripts/bake-algo-presets.ts -- --assemble   # rewrites src/rl/data/arena-presets.json from cache
```

## Project structure

```
src/
  app/            hooks: live simulation, trainer (worker), playback mode, toast
  components/     React UI; stage/ = Three.js engine (rigs, overlays, camera, pointer tools)
  rl/             trainer, algorithms/, policy + Welford stats, preset format, data/*.json
  sim/            MujocoRobotEnv, MJCF generation, contacts, headless evaluator, worker host/client
  types/          shared types and robot metadata
scripts/          headless training, preset baking, benchmark (vite-node)
e2e/              Playwright tests
docs/             screenshots, benchmark results
```

## Limitations

- The robots are simplified MJCF models written for this project, not the standard Gymnasium / DeepMind Control Suite tasks, so returns are not comparable to published results.
- The policy is tiny (≈750–850 parameters, deterministic, no recurrence) and is trained on flat ground; it does not generalise well to the other terrains or to strong perturbations.
- Training runs in a single worker thread; one iteration of 25 eight-second episodes takes 0.3-1.2 s in Node on a laptop CPU (more in the browser while it also renders), so in-browser training is meant for watching the optimizer, not for long runs.
- The benchmark uses 3 seeds and the default hyper-parameters for every algorithm. That is enough to show trends on these tasks, not to rank the algorithms in general.
- The arena's ARS and OpenAI-ES champions were tuned with per-algorithm seeds and step sizes (recorded in `src/rl/data/arena-presets.json`), so the race shows good runs of each method, not a controlled comparison.
- Mobile browsers work but are slow: physics, rendering and (optionally) training share a phone CPU.

## Android build (optional)

A Capacitor wrapper produces a debug APK; CI rebuilds it on every push to `main` and attaches it to the [`latest-apk` release](https://github.com/Xayn0/mujoco-rl-3d/releases/tag/latest-apk). To build locally (JDK 21 + Android SDK):

```bash
npm run build && npx cap add android && node scripts/configure-android.mjs && npx cap sync android
cd android && ./gradlew assembleDebug
```

## CI / CD

| Workflow | Trigger | Steps |
|---|---|---|
| `ci.yml` | push / PR to `main` | typecheck, lint, Vitest, production build |
| `deploy-pages.yml` | push to `main` | typecheck, tests, build, deploy to GitHub Pages |
| `build-apk.yml` | push to `main` | tests, build, debug APK, update the `latest-apk` release |

## References

- E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
- H. Mania, A. Guy, B. Recht. *Simple random search of static linear policies is competitive for reinforcement learning.* NeurIPS 2018.
- R. Ros, N. Hansen. *A simple modification in CMA-ES achieving linear time and space complexity.* PPSN X, 2008.
- T. Salimans, J. Ho, X. Chen, S. Sidor, I. Sutskever. *Evolution Strategies as a Scalable Alternative to Reinforcement Learning.* arXiv:1703.03864, 2017.
- D. P. Kingma, J. Ba. *Adam: A Method for Stochastic Optimization.* ICLR 2015.
- B. P. Welford. *Note on a method for calculating corrected sums of squares and products.* Technometrics 4(3), 1962.

## License

[MIT](LICENSE) © 2026 Zayn Alboudi
