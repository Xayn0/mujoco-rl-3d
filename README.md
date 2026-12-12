# MuJoCo RL 3D Studio

<p align="center">
  <img src="public/icon-192.png" alt="MuJoCo RL 3D Studio icon" width="120" />
</p>

Real-time 3D robotics and deep reinforcement learning in the browser, powered by **Google DeepMind MuJoCo 4.1.0 (WASM)**, **Three.js PBR WebGL**, and WebWorker-isolated gradient-free policy search (**ARS**, **Sep-CMA-ES**, **OpenAI ES**). Interactive **3D Kinetic Ball Cannon** and **Spring Tug** perturbation tools, live Center-of-Mass / ground-contact force vectors, baked trained champions, a Creator Studio for social video framing, an installable PWA and a Capacitor Android APK.

| | |
|---|---|
| **Live Web App** | <https://xayn0.github.io/mujoco-rl-3d/> |
| **Direct Android APK** | <https://github.com/Xayn0/mujoco-rl-3d/releases/download/latest-apk/MuJoCo-RL-3D-debug.apk> |

> The APK is a debug build rebuilt on every push to `main`. Allow "install from this source" on your Android device after downloading.

## Architecture

```
                       ┌──────────────────────────── React 19 + Tailwind 4 UI ───────────────────────────┐
                       │ HUD · robot tabs · camera / tool rail · Creator Studio · Gen 1 vs Champion       │
                       └───────────────┬───────────────────────────────────────────────┬─────────────────┘
                                       │ MjModel / MjData state                        │ postMessage
                         ┌─────────────▼──────────────┐                    ┌───────────▼───────────────┐
                         │  Main thread               │                    │  RL WebWorker             │
                         │  MuJoCo WASM (live robot)  │                    │  MuJoCo WASM (rollouts)   │
                         │  Three.js PBR renderer     │                    │  ARS / Sep-CMA-ES / ES    │
                         └────────────────────────────┘                    └───────────────────────────┘
```

- **Physics:** the official `@mujoco/mujoco` 4.1.0 WASM build compiles an MJCF scene per robot (flat, bumps or blocks terrain; adjustable gravity). Observations, torques and contacts come straight from `MjData`.
- **Rendering:** every MuJoCo geom is mirrored into Three.js PBR meshes (`MeshStandardMaterial`, soft shadows, ground grid) and updated from `xpos` / `xquat` each frame. Software WebGL (SwiftShader) is supported for headless CI.
- **Training isolation:** rollouts for the learner run inside a dedicated WebWorker with its own MuJoCo instance, so UI and live simulation stay at full frame rate while the policy improves.
- **Policy:** a deterministic MLP `obs → [16, 12] → actDim`, `tanh` on every hidden layer and on the action layer (outputs in `[-1, 1]`, scaled to actuator ranges).

### Robots

| Robot | DOF | Obs dim | Notes |
|---|---|---|---|
| **Ant-3D Explorer** | 8 | 27 | Spider quadruped, diagonal gaits |
| **Spot-X Quadruped** | 8 | 27 | Boston-style robot dog, dynamic trot and disturbance recovery |
| **Humanoid-3D** | 10 | 31 | Biped balancing roll, pitch and yaw with hip / knee / ankle / arm torque |

Observation layout: torso height error, torso quaternion, linear and angular velocity, relative joint positions `q`, joint velocities `q̇`.

## Learning algorithms

All three optimizers are black-box, gradient-free policy searches over the flattened weight vector `θ ∈ ℝᴾ`. Defaults: population `24`, elite fraction `0.35`, `σ = 0.14`, learning rate `0.06`, 8 s episodes, `g = 9.81`.

### ARS (Augmented Random Search V2-t, Mania et al. 2018)

For `N = ⌊population / 2⌋` directions `δₖ ~ 𝒩(0, I)`, evaluate the antithetic pair

```
R₊ₖ = R(π_{θ + σ δₖ}),    R₋ₖ = R(π_{θ − σ δₖ})
```

Keep the top `b = round(eliteFraction · N)` directions ranked by `max(R₊ₖ, R₋ₖ)`, then

```
σ_R = std({R₊ₖ, R₋ₖ : k ∈ top-b})
θ ← θ + ( α / (b · σ_R) ) · Σ_{k ∈ top-b} ( R₊ₖ − R₋ₖ ) δₖ
```

### Sep-CMA-ES (Ros & Hansen 2008)

Separable CMA-ES keeps a diagonal covariance `C = diag(cᵢ)` for linear-time updates on the ~700-parameter policies. With `λ = population` and `μ = ⌊λ/2⌋` log-ranked recombination weights `wᵢ`:

```
xₖ = m + σ_g · √C ⊙ yₖ,      yₖ ~ 𝒩(0, I)
m  ← m + σ_g · Σᵢ₌₁^μ wᵢ · √C ⊙ y₍ᵢ:λ₎
σ_g ← σ_g · exp( (c_σ / d_σ) · (‖p_σ‖ / E‖𝒩(0,I)‖ − 1) )          (cumulative step-size adaptation)
```

The diagonal `C` is updated from the rank-one and rank-μ terms, and every effective per-coordinate standard deviation `σ_g · √cᵢ` is clamped into `[0.01, 0.8]`.

### OpenAI ES (Salimans et al. 2017)

Antithetic sampling with centered rank shaping `r̂ ∈ [−½, ½]` (ties averaged) and an Adam optimizer on the estimated gradient:

```
ĝ = ( 1 / (2 N σ) ) · Σₖ ( r̂₊ₖ − r̂₋ₖ ) εₖ
θ ← Adam(θ, ĝ)
```

### Welford observation normalization

Every rollout feeds raw observations into a numerically stable running estimator (Welford's online algorithm), one per dimension:

```
n  ← n + 1
δ  ← xₙ − μₙ₋₁
μₙ ← μₙ₋₁ + δ / n
M₂ ← M₂ + δ · (xₙ − μₙ)
σₙ = √( M₂ / n ),   x̂ = clip( (x − μ) / max(σ, 0.05), −8, 8 )
```

Normalization is only handed to genomes once at least 8 samples exist, non-finite samples are ignored, and the final `obsMean` / `obsStd` ship inside each trained genome so the live viewer reproduces training exactly.

## Verified benchmark (real MuJoCo 4.1.0)

Baked champions are trained headlessly in real MuJoCo on flat terrain (`scripts/train-mujoco-presets.ts`). Every number below is re-measured from the exact rounded weights stored in the app, over a full 8 s episode.

| Robot | Gen 1 baseline | Trained champion | Survived |
|---|---|---|---|
| **Ant-3D** | 3.65 m | **13.36 m** | 8.00 s, full upright |
| **Spot-X Quadruped** | 0.37 m | **20.38 m** | 8.00 s, full upright |
| **Humanoid-3D** | 0.08 m | **4.63 m** | 8.00 s, full upright |

Use **Gen 1 vs Champion** to flip between the untrained baseline and the champion in the same scene, **Load Preset** to restore a baked milestone, and **+5 Iters** to run a live turbo burst in the WebWorker and watch the iteration counter and distance climb.

## Perturbation tools

- **3D Kinetic Ball Cannon:** fires a real MuJoCo dynamic sphere from the camera into the robot. The impulse is physical, so the policy has to recover balance.
- **3D Spring Tug:** drags the torso with a virtual spring-damper force, with the tether drawn in the scene.
- **Force vectors:** live Center-of-Mass and ground-contact force overlays make recovery strategies visible.
- **Cameras:** Chase, Hero, Side and Orbit framings.

## Creator Studio

Frame and export content for social platforms straight from the 3D viewport:

| Aspect | Use |
|---|---|
| **9:16** | Reels / TikTok / Shorts |
| **16:9** | YouTube |
| **1:1** | Square posts |

Save a thumbnail PNG of the current frame with one tap.

## Development

```bash
npm ci
npm run dev            # Vite dev server
npm test               # Vitest (RL math, MJCF, evaluator, UI)
npm run typecheck      # tsc --noEmit
npm run build          # tsc -b && vite build
```

Retrain the baked champions (real MuJoCo, headless): `npx vite-node scripts/train-mujoco-presets.ts`.

### End-to-end tests (Playwright)

The suite drives real WebGL 3D (SwiftShader) against the production bundle on port `4176` in three viewports: `desktop` (1280×800), `mobile-phone` (390×844) and `android-tablet` (1024×768). It fails on any `pageerror`, any non-favicon `console.error` or horizontal overflow, and writes screenshots to `e2e/screenshots/`.

```bash
npx playwright install chromium
npm run build
npm run test:e2e
```

### Icons

`public/icon.svg` is the source artwork. Regenerate the RGBA PNGs (`public/icon-192.png`, `public/icon-512.png`) with:

```bash
node scripts/render-icons.mjs
```

### Android APK (Capacitor 7)

Requirements: JDK 21 and the Android SDK.

```bash
npm ci
npm run build
npx cap add android                  # first time only
node scripts/configure-android.mjs   # app name, dark theme, hardened manifest, launcher icons
npx cap sync android
cd android && ./gradlew assembleDebug
# → android/app/build/outputs/apk/debug/app-debug.apk
```

`configure-android.mjs` is idempotent. It sets `usesCleartextTraffic="false"`, `allowBackup="false"` and `resizeableActivity="true"`, strips every permission except `INTERNET`, paints the status and navigation bars `#060913`, and installs raster plus adaptive launcher icons from `public/icon-512.png`. App id: `dev.xayn0.mujocorl3d`; WebView debugging is disabled.

### CI / CD

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | push / PR to `main` | `tsc --noEmit`, Vitest, production build (Node 22) |
| `deploy-pages.yml` | push to `main` | Build and deploy to GitHub Pages |
| `build-apk.yml` | push to `main` | Build the debug APK with read-only permissions, then a separate `publish` job (only job with `contents: write`) moves the `latest-apk` tag and updates the release |

## Sibling studios

- **NeuralLab Studio:** <https://xayn0.github.io/neural-lab-studio/>
- **EvoBot Studio:** <https://xayn0.github.io/evobot-studio/>
- **PocketPlay OS:** <https://xayn0.github.io/pocketplay-os/>

## References

- Todorov, Erez, Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
- Mania, Guy, Recht. *Simple random search provides a competitive approach to reinforcement learning.* NeurIPS 2018.
- Ros, Hansen. *A simple modification in CMA-ES achieving linear time and space complexity.* PPSN 2008.
- Salimans, Ho, Chen, Sidor, Sutskever. *Evolution Strategies as a Scalable Alternative to Reinforcement Learning.* 2017.
- Welford. *Note on a method for calculating corrected sums of squares and products.* Technometrics 1962.
