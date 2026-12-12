import type { RobotId3D, Terrain3DId } from '../types/rl3d';

/**
 * MJCF scene builders for the three articulated MuJoCo robots, the three terrains, and the
 * four dodgeball rigid bodies. Every robot geom uses contype=1 / conaffinity=0 so limbs never
 * self-collide while still touching the floor, obstacles, and fired balls (contype=1 / conaffinity=1).
 */

export const BALL_COUNT = 4;
export const BALL_RADIUS = 0.18;
export const BALL_MASS = 2.2;

const fmt = (n: number): string => {
  const r = Math.round(n * 1e5) / 1e5;
  return Object.is(r, -0) ? '0' : String(r);
};
const vec = (...ns: number[]): string => ns.map(fmt).join(' ');

/** Leg layout shared by the quadrupeds: label, hip position sign in x/y. */
const LEGS = [
  { label: 'FL', sx: 1, sy: 1 },
  { label: 'FR', sx: 1, sy: -1 },
  { label: 'BL', sx: -1, sy: 1 },
  { label: 'BR', sx: -1, sy: -1 },
] as const;

function antBody(): { body: string; actuators: string } {
  const hipR = 0.27;
  const thighLen = 0.26;
  const shinOut = 0.2;
  const torsoZ = 0.52;
  // Hips sit at torso center height; the foot sphere (r=0.045) touches the floor when the torso is at ~0.48.
  const shinDrop = 0.48 - 0.045;
  const legs = LEGS.map(({ label, sx, sy }, i) => {
    const ux = (sx * Math.SQRT2) / 2;
    const uy = (sy * Math.SQRT2) / 2;
    // Ankle axis is the horizontal perpendicular of the leg direction, oriented so +ankle lifts the foot.
    const ax = -uy;
    const ay = ux;
    return `
      <body name="${label}_thigh" pos="${vec(hipR * ux, hipR * uy, 0)}">
        <joint name="${label}_hip" type="hinge" axis="0 0 1" range="-0.65 0.65" stiffness="18" damping="1.5" armature="0.02"/>
        <geom name="${label}_thigh_geom" type="capsule" fromto="${vec(0, 0, 0, thighLen * ux, thighLen * uy, 0)}" size="0.05" mass="0.5" rgba="0.82 0.86 0.92 1"/>
        <body name="${label}_shin" pos="${vec(thighLen * ux, thighLen * uy, 0)}">
          <joint name="${label}_ankle" type="hinge" axis="${vec(ax, ay, 0)}" range="-0.6 0.75" stiffness="42" damping="1.5" armature="0.02"/>
          <geom name="${label}_shin_geom" type="capsule" fromto="${vec(0, 0, 0, shinOut * ux, shinOut * uy, -shinDrop)}" size="0.04" mass="0.45" rgba="0.18 0.22 0.3 1"/>
          <geom name="foot_${i}" type="sphere" pos="${vec(shinOut * ux, shinOut * uy, -shinDrop)}" size="0.045" mass="0.08" rgba="0.1 0.95 0.85 1"/>
        </body>
      </body>`;
  }).join('');
  const actuators = LEGS.map(
    ({ label }) => `
    <motor name="${label}_hip_motor" joint="${label}_hip" gear="48" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="${label}_ankle_motor" joint="${label}_ankle" gear="56" ctrlrange="-1 1" ctrllimited="true"/>`,
  ).join('');
  const body = `
    <body name="torso" pos="0 0 ${torsoZ}">
      <freejoint name="root"/>
      <geom name="torso_core" type="sphere" size="0.2" mass="4.2" rgba="0.92 0.94 0.98 1"/>
      <geom name="torso_ring" type="cylinder" size="0.27 0.05" mass="1.6" rgba="0.2 0.24 0.32 1"/>
      <geom name="sensor" type="box" pos="0.2 0 0.07" size="0.05 0.09 0.025" mass="0.05" rgba="0.1 0.9 1 1"/>${legs}
    </body>`;
  return { body, actuators };
}

function quadrupedBody(): { body: string; actuators: string } {
  const torsoZ = 0.46;
  const L = 0.22;
  // Rest pose: thigh tilted forward by alpha, shin tilted back by alpha -> knee angle -2*alpha.
  const footR = 0.03;
  const reach = 0.44 - footR;
  const alpha = Math.acos(reach / (2 * L));
  const kneeRef = -2 * alpha;
  const legs = LEGS.map(({ label, sx, sy }, i) => {
    const hx = sx * 0.22;
    const hy = sy * 0.16;
    const kx = L * Math.sin(alpha);
    const kz = -L * Math.cos(alpha);
    return `
      <body name="${label}_thigh" pos="${vec(hx, hy, 0)}">
        <joint name="${label}_hip" type="hinge" axis="0 1 0" range="-0.7 0.8" stiffness="26" damping="1.4" armature="0.02"/>
        <geom name="${label}_thigh_geom" type="capsule" fromto="${vec(0, 0, 0, kx, 0, kz)}" size="0.034" mass="0.85" rgba="0.95 0.78 0.12 1"/>
        <body name="${label}_shin" pos="${vec(kx, 0, kz)}">
          <joint name="${label}_knee" type="hinge" axis="0 1 0" ref="${fmt(kneeRef)}" springref="${fmt(kneeRef)}" range="-1.4 -0.2" stiffness="30" damping="1.4" armature="0.02"/>
          <geom name="${label}_shin_geom" type="capsule" fromto="${vec(0, 0, 0, -kx, 0, kz)}" size="0.024" mass="0.4" rgba="0.16 0.18 0.22 1"/>
          <geom name="foot_${i}" type="sphere" pos="${vec(-kx, 0, kz)}" size="${fmt(footR)}" mass="0.08" friction="1.1 0.02 0.01" rgba="0.1 0.95 0.85 1"/>
        </body>
      </body>`;
  }).join('');
  const actuators = LEGS.map(
    ({ label }) => `
    <motor name="${label}_hip_motor" joint="${label}_hip" gear="44" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="${label}_knee_motor" joint="${label}_knee" gear="42" ctrlrange="-1 1" ctrllimited="true"/>`,
  ).join('');
  const body = `
    <body name="torso" pos="0 0 ${torsoZ}">
      <freejoint name="root"/>
      <geom name="torso_chassis" type="box" size="0.28 0.14 0.07" mass="8" rgba="0.95 0.78 0.12 1"/>
      <geom name="torso_spine" type="box" pos="0 0 0.072" size="0.2 0.08 0.012" mass="0.3" rgba="0.14 0.16 0.2 1"/>
      <geom name="sensor" type="box" pos="0.285 0 0.02" size="0.018 0.1 0.03" mass="0.1" rgba="0.1 0.9 1 1"/>${legs}
    </body>`;
  return { body, actuators };
}

function humanoidBody(): { body: string; actuators: string } {
  const sides = [
    { side: 'L', sy: 1 },
    { side: 'R', sy: -1 },
  ] as const;
  const legs = sides.map(({ side, sy }, i) => `
      <body name="${side}_hip" pos="${vec(0, sy * 0.1, -0.14)}">
        <joint name="${side}_hipx" type="hinge" axis="1 0 0" range="-0.3 0.3" stiffness="110" damping="5" armature="0.04"/>
        <geom name="${side}_hip_geom" type="sphere" size="0.07" mass="0.6" rgba="0.2 0.24 0.32 1"/>
        <body name="${side}_thigh">
          <joint name="${side}_hipy" type="hinge" axis="0 1 0" range="-1.4 0.6" stiffness="120" damping="5" armature="0.04"/>
          <geom name="${side}_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.41" size="0.06" mass="2.6" rgba="0.86 0.88 0.94 1"/>
          <body name="${side}_shin" pos="0 0 -0.41">
            <joint name="${side}_knee" type="hinge" axis="0 1 0" range="-0.05 2.2" stiffness="110" damping="4" armature="0.03"/>
            <geom name="${side}_shin_geom" type="capsule" fromto="0 0 0 0 0 -0.41" size="0.05" mass="2.2" rgba="0.2 0.24 0.32 1"/>
            <body name="${side}_foot" pos="0 0 -0.41">
              <joint name="${side}_ankle" type="hinge" axis="0 1 0" range="-0.7 0.7" stiffness="220" damping="6" armature="0.02"/>
              <geom name="foot_${i}" type="box" pos="0.035 0 -0.04" size="0.12 0.06 0.025" mass="0.8" friction="1.2 0.02 0.01" rgba="0.1 0.95 0.85 1"/>
            </body>
          </body>
        </body>
      </body>`).join('');
  const arms = sides.map(({ side, sy }) => `
      <body name="${side}_arm" pos="${vec(0, sy * 0.19, 0.2)}">
        <joint name="${side}_shoulder" type="hinge" axis="0 1 0" range="-1.2 1.2" stiffness="12" damping="1" armature="0.01"/>
        <geom name="${side}_arm_geom" type="capsule" fromto="${vec(0, 0, 0, 0.02, sy * 0.05, -0.44)}" size="0.04" mass="1.3" rgba="0.86 0.88 0.94 1"/>
      </body>`).join('');
  const actuators = sides.map(({ side }) => `
    <motor name="${side}_hipy_motor" joint="${side}_hipy" gear="110" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="${side}_hipx_motor" joint="${side}_hipx" gear="70" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="${side}_knee_motor" joint="${side}_knee" gear="110" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="${side}_ankle_motor" joint="${side}_ankle" gear="70" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="${side}_arm_motor" joint="${side}_shoulder" gear="18" ctrlrange="-1 1" ctrllimited="true"/>`).join('');
  const body = `
    <body name="torso" pos="0 0 1.06">
      <freejoint name="root"/>
      <geom name="torso_chest" type="capsule" fromto="0 0 -0.04 0 0 0.24" size="0.12" mass="8" rgba="0.92 0.94 0.98 1"/>
      <geom name="torso_pelvis" type="capsule" fromto="0 -0.1 -0.12 0 0.1 -0.12" size="0.08" mass="3" rgba="0.2 0.24 0.32 1"/>
      <geom name="torso_head" type="sphere" pos="0 0 0.43" size="0.1" mass="1.4" rgba="0.92 0.94 0.98 1"/>
      <geom name="sensor" type="box" pos="0.085 0 0.44" size="0.025 0.075 0.022" mass="0.05" rgba="0.1 0.9 1 1"/>${arms}${legs}
    </body>`;
  return { body, actuators };
}

function terrainGeoms(terrain: Terrain3DId): string {
  if (terrain === 'bumps') {
    const heights = [0.03, 0.045, 0.06, 0.04, 0.055, 0.035];
    return heights
      .map((h, i) => {
        // Horizontal cylinder (axis along y) sunk into the floor so only a low rounded crown shows.
        const r = 0.16;
        return `
    <geom name="bump_${i}" type="cylinder" pos="${vec(2.0 + i * 1.15, 0, h - r)}" euler="90 0 0" size="${vec(r, 3)}" contype="1" conaffinity="1" rgba="0.55 0.42 0.95 1" friction="1.0 0.02 0.01"/>`;
      })
      .join('');
  }
  if (terrain === 'blocks') {
    const heights = [0.06, 0.08, 0.07, 0.09, 0.065, 0.085, 0.075, 0.06];
    return heights
      .map(
        (h, i) => `
    <geom name="block_${i}" type="box" pos="${vec(2.2 + i * 0.8, i % 2 === 0 ? 0.25 : -0.25, h / 2)}" size="${vec(0.32, 0.75, h / 2)}" contype="1" conaffinity="1" rgba="0.98 0.6 0.2 1" friction="1.0 0.02 0.01"/>`,
      )
      .join('');
  }
  if (terrain === 'ramps') {
    // Smooth ascending wedge -> plateau -> descending wedge humps; every slab is a world box whose
    // top face runs exactly from (xa, za) to (xb, zb) so the surface is continuous with the floor.
    const halfWidth = 1.1;
    const thick = 0.06;
    const slab = (name: string, xa: number, za: number, xb: number, zb: number, rgba: string): string => {
      const dx = xb - xa;
      const dz = zb - za;
      const len = Math.hypot(dx, dz);
      const nx = -dz / len;
      const nz = dx / len;
      const pitch = -Math.atan2(dz, dx);
      const cx = (xa + xb) / 2 - nx * thick;
      const cz = (za + zb) / 2 - nz * thick;
      return `
    <geom name="${name}" type="box" pos="${vec(cx, 0, cz)}" euler="${vec(0, pitch, 0)}" size="${vec(len / 2 + 0.04, halfWidth, thick)}" contype="1" conaffinity="1" rgba="${rgba}" friction="1.1 0.02 0.01"/>`;
    };
    const humps = [
      { x0: 2.0, h: 0.08, run: 1.3, top: 0.7 },
      { x0: 6.2, h: 0.12, run: 1.5, top: 0.9 },
      { x0: 10.8, h: 0.1, run: 1.4, top: 0.8 },
    ];
    return humps
      .map(({ x0, h, run, top }, i) => {
        const x1 = x0 + run;
        const x2 = x1 + top;
        const x3 = x2 + run;
        return (
          slab(`ramp_up_${i}`, x0, 0, x1, h, '0.2 0.85 0.75 1') +
          slab(`ramp_top_${i}`, x1, h, x2, h, '0.16 0.6 0.95 1') +
          slab(`ramp_down_${i}`, x2, h, x3, 0, '0.2 0.85 0.75 1')
        );
      })
      .join('');
  }
  if (terrain === 'slalom') {
    // Staggered neon pillars flanking the runway: a straight gait threads the gaps, a drifting one clips them.
    return Array.from({ length: SLALOM_PILLARS }, (_, i) => {
      const y = (i % 2 === 0 ? 1 : -1) * 0.78;
      const rgba = i % 2 === 0 ? '0.95 0.2 0.85 1' : '0.2 0.9 1 1';
      return `
    <geom name="pillar_${i}" type="cylinder" pos="${vec(2.2 + i * 1.5, y, 0.45)}" size="0.1 0.45" contype="1" conaffinity="1" rgba="${rgba}" friction="0.6 0.02 0.01"/>`;
    }).join('');
  }
  return '';
}

/** Neon pillars generated for the 'slalom' terrain. */
export const SLALOM_PILLARS = 8;

/** Number of static obstacle geoms each terrain adds to the world body. */
export const TERRAIN_OBSTACLE_COUNT: Record<Terrain3DId, number> = {
  flat: 0,
  bumps: 6,
  blocks: 8,
  ramps: 9,
  slalom: SLALOM_PILLARS,
};

function ballBodies(): string {
  return Array.from(
    { length: BALL_COUNT },
    (_, i) => `
    <body name="ball_${i}" pos="0 ${i} -12">
      <freejoint name="ball_${i}_joint"/>
      <geom name="ball_${i}_geom" type="sphere" size="${BALL_RADIUS}" mass="${BALL_MASS}" rgba="0.98 0.35 0.45 1" friction="0.7 0.01 0.01" contype="1" conaffinity="1"/>
    </body>`,
  ).join('');
}

/**
 * Builds a complete, self-contained MJCF XML scene (no external assets) for the given robot,
 * terrain, and gravity magnitude (m/s^2, positive = downward).
 */
export function buildRobotMjcfXml(robot: RobotId3D, terrain: Terrain3DId, gravity: number): string {
  const g = Number.isFinite(gravity) ? Math.max(0, gravity) : 9.81;
  const { body, actuators } =
    robot === 'ant3d' ? antBody() : robot === 'quadruped3d' ? quadrupedBody() : humanoidBody();
  return `<mujoco model="${robot}_${terrain}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" iterations="35" solver="Newton" gravity="0 0 -${fmt(g)}"/>
  <default>
    <geom contype="1" conaffinity="0" condim="3" friction="1.0 0.02 0.01" solref="0.01 1"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.11 0.13 0.17" rgb2="0.16 0.19 0.24" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="60 60" reflectance="0.15"/>
  </asset>
  <worldbody>
    <light name="sun" pos="0 0 6" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="60 60 0.1" material="grid" rgba="0.14 0.16 0.2 1" contype="1" conaffinity="1" condim="3" friction="1.0 0.02 0.01"/>${terrainGeoms(terrain)}${body}${ballBodies()}
  </worldbody>
  <actuator>${actuators}
  </actuator>
</mujoco>
`;
}
