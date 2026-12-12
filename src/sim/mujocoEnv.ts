import type { DoubleBuffer, MainModule, MjData, MjModel } from '@mujoco/mujoco';
import {
  ROBOT_META_3D,
  type ContactForce3D,
  type GeomRole3D,
  type GeomShape3D,
  type GeomVisualSpec,
  type RL3DConfig,
  type RobotMeta3D,
  type SimFrame3D,
} from '../types/rl3d';
import { BALL_COUNT, BALL_MASS, buildRobotMjcfXml } from './mjcfModels';
import { loadMujocoModule } from './mujocoLoader';

/** MuJoCo physics timestep baked into every MJCF scene. */
export const PHYSICS_DT = 0.004;
/** Physics substeps per policy control step. */
export const SUBSTEPS = 4;
/** Policy control period: 4 MuJoCo steps x 0.004 s. */
export const CONTROL_DT = 0.016;

const SPRING_TUG_MAX_FORCE = 180;
const QVEL_OBS_SCALE = 0.1;
const OBS_CLIP = 10;
const MAX_CONTACTS = 48;

interface FallLimits {
  minZ: number;
  minUpright: number;
}

const FALL_LIMITS: Record<RobotMeta3D['id'], FallLimits> = {
  ant3d: { minZ: 0.18, minUpright: 0.1 },
  quadruped3d: { minZ: 0.2, minUpright: 0.35 },
  humanoid3d: { minZ: 0.62, minUpright: 0.55 },
};

const finiteOr = (v: number, fallback = 0): number => (Number.isFinite(v) ? v : fallback);
const clampObs = (v: number): number => Math.max(-OBS_CLIP, Math.min(OBS_CLIP, finiteOr(v)));

/** Row-major 3x3 rotation matrix at `o` -> unit quaternion [w, x, y, z] written into `out` at `oo`. */
function mat2quat(m: ArrayLike<number>, o: number, out: Float32Array, oo: number): void {
  const r00 = m[o], r01 = m[o + 1], r02 = m[o + 2];
  const r10 = m[o + 3], r11 = m[o + 4], r12 = m[o + 5];
  const r20 = m[o + 6], r21 = m[o + 7], r22 = m[o + 8];
  const tr = r00 + r11 + r22;
  let w: number, x: number, y: number, z: number;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1) * 2;
    w = 0.25 * s;
    x = (r21 - r12) / s;
    y = (r02 - r20) / s;
    z = (r10 - r01) / s;
  } else if (r00 > r11 && r00 > r22) {
    const s = Math.sqrt(1 + r00 - r11 - r22) * 2;
    w = (r21 - r12) / s;
    x = 0.25 * s;
    y = (r01 + r10) / s;
    z = (r02 + r20) / s;
  } else if (r11 > r22) {
    const s = Math.sqrt(1 + r11 - r00 - r22) * 2;
    w = (r02 - r20) / s;
    x = (r01 + r10) / s;
    y = 0.25 * s;
    z = (r12 + r21) / s;
  } else {
    const s = Math.sqrt(1 + r22 - r00 - r11) * 2;
    w = (r10 - r01) / s;
    x = (r02 + r20) / s;
    y = (r12 + r21) / s;
    z = 0.25 * s;
  }
  const n = Math.hypot(w, x, y, z);
  if (!(n > 1e-9) || !Number.isFinite(n)) {
    out[oo] = 1;
    out[oo + 1] = 0;
    out[oo + 2] = 0;
    out[oo + 3] = 0;
    return;
  }
  // Canonical hemisphere (w >= 0) keeps renderer slerps stable.
  const sgn = w < 0 ? -1 / n : 1 / n;
  out[oo] = w * sgn;
  out[oo + 1] = x * sgn;
  out[oo + 2] = y * sgn;
  out[oo + 3] = z * sgn;
}

/**
 * Real Google DeepMind MuJoCo 4.1.0 WASM locomotion environment for the 3D robots.
 * One instance owns one MjModel + MjData pair; call dispose() to free WASM memory.
 */
export class MujocoRobotEnv {
  static async create(config: RL3DConfig): Promise<MujocoRobotEnv> {
    const mj = await loadMujocoModule();
    return new MujocoRobotEnv(mj, config);
  }

  static async createAbortable(
    config: RL3DConfig,
    shouldAbort: () => boolean,
  ): Promise<MujocoRobotEnv | null> {
    const mj = await loadMujocoModule();
    if (shouldAbort()) return null;
    return new MujocoRobotEnv(mj, config);
  }

  readonly meta: RobotMeta3D;
  readonly config: RL3DConfig;
  readonly obsDim: number;
  readonly actDim: number;
  readonly ngeom: number;

  private readonly mj: MainModule;
  private model: MjModel | null;
  private data: MjData | null;
  private contactBuf: DoubleBuffer | null;
  private readonly gravity: number;
  private readonly limits: FallLimits;

  private readonly torsoBody: number;
  private readonly rootQposAdr: number;
  private readonly rootDofAdr: number;
  private readonly actQposAdr: number[] = [];
  private readonly actDofAdr: number[] = [];
  private readonly actQpos0: number[] = [];
  private readonly footGeoms: number[] = [];
  private readonly ballBodies: number[] = [];
  private readonly ballGeoms: number[] = [];
  private readonly ballQposAdr: number[] = [];
  private readonly ballDofAdr: number[] = [];
  private readonly ballActive: boolean[] = new Array<boolean>(BALL_COUNT).fill(false);
  private readonly isGroundGeom: Uint8Array;
  private readonly isTorsoGeom: Uint8Array;
  private readonly geomSpecs: GeomVisualSpec[];

  private nextBall = 0;
  private springTarget: [number, number, number] | null = null;
  private springStiffness = 260;
  private stepCount = 0;
  private returnScore = 0;
  private startX = 0;
  private alive = true;

  constructor(mj: MainModule, config: RL3DConfig) {
    this.mj = mj;
    this.config = config;
    this.meta = ROBOT_META_3D[config.robot];
    this.obsDim = this.meta.obsDim;
    this.actDim = this.meta.actDim;
    this.limits = FALL_LIMITS[config.robot];
    this.gravity = Number.isFinite(config.gravity) ? Math.max(0, config.gravity) : 9.81;

    const model = mj.from_xml_string(buildRobotMjcfXml(config.robot, config.terrain, this.gravity));
    const data = new mj.MjData(model);
    this.model = model;
    this.data = data;
    this.contactBuf = new mj.DoubleBuffer(6);
    this.ngeom = model.ngeom;

    if (model.nu !== this.actDim) {
      this.dispose();
      throw new Error(`MJCF for ${config.robot} has ${model.nu} actuators, expected ${this.actDim}`);
    }

    const BODY = mj.mjtObj.mjOBJ_BODY.value;
    const GEOM = mj.mjtObj.mjOBJ_GEOM.value;
    const JOINT = mj.mjtObj.mjOBJ_JOINT.value;

    this.torsoBody = mj.mj_name2id(model, BODY, 'torso');
    const rootJoint = mj.mj_name2id(model, JOINT, 'root');
    this.rootQposAdr = model.jnt_qposadr[rootJoint];
    this.rootDofAdr = model.jnt_dofadr[rootJoint];

    const trnid = model.actuator_trnid as Int32Array;
    const jointToActuator = new Map<number, number>();
    for (let a = 0; a < model.nu; a++) {
      const j = trnid[a * 2];
      jointToActuator.set(j, a);
      this.actQposAdr.push(model.jnt_qposadr[j]);
      this.actDofAdr.push(model.jnt_dofadr[j]);
      this.actQpos0.push(model.qpos0[model.jnt_qposadr[j]]);
    }

    for (let i = 0; i < 8; i++) {
      const g = mj.mj_name2id(model, GEOM, `foot_${i}`);
      if (g >= 0) this.footGeoms.push(g);
    }
    for (let i = 0; i < BALL_COUNT; i++) {
      const b = mj.mj_name2id(model, BODY, `ball_${i}`);
      const j = mj.mj_name2id(model, JOINT, `ball_${i}_joint`);
      this.ballBodies.push(b);
      this.ballGeoms.push(mj.mj_name2id(model, GEOM, `ball_${i}_geom`));
      this.ballQposAdr.push(model.jnt_qposadr[j]);
      this.ballDofAdr.push(model.jnt_dofadr[j]);
    }

    this.isGroundGeom = new Uint8Array(model.ngeom);
    this.isTorsoGeom = new Uint8Array(model.ngeom);
    this.geomSpecs = this.buildGeomSpecs(jointToActuator);
    for (const spec of this.geomSpecs) {
      if (spec.role === 'ground' || spec.role === 'obstacle') this.isGroundGeom[spec.geomIndex] = 1;
      if (spec.bodyName === 'torso') this.isTorsoGeom[spec.geomIndex] = 1;
    }

    this.reset();
  }

  private requireLive(): { model: MjModel; data: MjData } {
    if (!this.model || !this.data) throw new Error('MujocoRobotEnv has been disposed');
    return { model: this.model, data: this.data };
  }

  private buildGeomSpecs(jointToActuator: Map<number, number>): GeomVisualSpec[] {
    const { model } = this.requireLive();
    const mj = this.mj;
    const T = mj.mjtGeom;
    const shapeOf = new Map<number, GeomShape3D>([
      [T.mjGEOM_PLANE.value, 'plane'],
      [T.mjGEOM_SPHERE.value, 'sphere'],
      [T.mjGEOM_ELLIPSOID.value, 'sphere'],
      [T.mjGEOM_CAPSULE.value, 'capsule'],
      [T.mjGEOM_CYLINDER.value, 'cylinder'],
      [T.mjGEOM_BOX.value, 'box'],
    ]);
    const BODY = mj.mjtObj.mjOBJ_BODY.value;
    const GEOM = mj.mjtObj.mjOBJ_GEOM.value;
    const geomType = model.geom_type as Int32Array;
    const geomSize = model.geom_size as Float64Array;
    const geomRgba = model.geom_rgba as Float32Array;
    const geomBody = model.geom_bodyid as Int32Array;
    const jntBody = model.jnt_bodyid as Int32Array;

    const bodyActuator = new Map<number, number>();
    for (let j = 0; j < model.njnt; j++) {
      const a = jointToActuator.get(j);
      if (a !== undefined && !bodyActuator.has(jntBody[j])) bodyActuator.set(jntBody[j], a);
    }

    const specs: GeomVisualSpec[] = [];
    for (let g = 0; g < model.ngeom; g++) {
      const body = geomBody[g];
      const name = mj.mj_id2name(model, GEOM, g) || `geom_${g}`;
      const bodyName = mj.mj_id2name(model, BODY, body) || (body === 0 ? 'world' : `body_${body}`);
      let role: GeomRole3D;
      if (name === 'floor') role = 'ground';
      else if (body === 0) role = 'obstacle';
      else if (name.startsWith('ball_')) role = 'ball';
      else if (name.startsWith('sensor') || name.includes('visor') || name.includes('lidar')) role = 'sensor';
      else if (name.startsWith('foot_')) role = 'foot';
      else if (body === this.torsoBody) role = 'torso';
      else role = 'limb';
      const spec: GeomVisualSpec = {
        geomIndex: g,
        name,
        bodyName,
        shape: shapeOf.get(geomType[g]) ?? 'box',
        size: [geomSize[g * 3], geomSize[g * 3 + 1], geomSize[g * 3 + 2]],
        rgba: [geomRgba[g * 4], geomRgba[g * 4 + 1], geomRgba[g * 4 + 2], geomRgba[g * 4 + 3]],
        role,
      };
      const actuatorIndex = bodyActuator.get(body);
      if (actuatorIndex !== undefined && (role === 'limb' || role === 'foot')) spec.actuatorIndex = actuatorIndex;
      specs.push(spec);
    }
    return specs;
  }

  /** Static per-geom render descriptors (copied so callers cannot mutate env state). */
  getGeomSpecs(): GeomVisualSpec[] {
    return this.geomSpecs.map((s) => ({ ...s, size: [...s.size], rgba: [...s.rgba] }));
  }

  get isAlive(): boolean {
    return this.alive;
  }

  get time(): number {
    return this.data ? this.data.time : 0;
  }

  reset(): number[] {
    const { model, data } = this.requireLive();
    this.mj.mj_resetData(model, data);
    this.ballActive.fill(false);
    this.nextBall = 0;
    this.springTarget = null;
    for (let i = 0; i < BALL_COUNT; i++) this.setBallCollidable(i, false);
    this.holdParkedBalls();
    this.mj.mj_forward(model, data);
    this.stepCount = 0;
    this.returnScore = 0;
    this.alive = true;
    this.startX = data.xpos[this.torsoBody * 3];
    return this.observe();
  }

  private setBallCollidable(i: number, on: boolean): void {
    const { model } = this.requireLive();
    const g = this.ballGeoms[i];
    model.geom_contype[g] = on ? 1 : 0;
    model.geom_conaffinity[g] = on ? 1 : 0;
  }

  /**
   * Un-fired balls wait below the floor with collisions disabled, zero velocity, and an
   * exact counter-gravity force so they never drift.
   */
  private holdParkedBalls(): void {
    const { data } = this.requireLive();
    const qpos = data.qpos;
    const qvel = data.qvel;
    const xfrc = data.xfrc_applied;
    for (let i = 0; i < BALL_COUNT; i++) {
      if (this.ballActive[i]) continue;
      const qa = this.ballQposAdr[i];
      const da = this.ballDofAdr[i];
      qpos[qa] = -5;
      qpos[qa + 1] = i - 1.5;
      qpos[qa + 2] = -8;
      qpos[qa + 3] = 1;
      qpos[qa + 4] = 0;
      qpos[qa + 5] = 0;
      qpos[qa + 6] = 0;
      for (let k = 0; k < 6; k++) qvel[da + k] = 0;
      const b = this.ballBodies[i] * 6;
      xfrc[b] = 0;
      xfrc[b + 1] = 0;
      xfrc[b + 2] = BALL_MASS * this.gravity;
      xfrc[b + 3] = 0;
      xfrc[b + 4] = 0;
      xfrc[b + 5] = 0;
    }
  }

  private applySpringTug(): void {
    const { data } = this.requireLive();
    const xfrc = data.xfrc_applied;
    const t = this.torsoBody * 6;
    if (!this.springTarget) {
      xfrc[t] = 0;
      xfrc[t + 1] = 0;
      xfrc[t + 2] = 0;
      return;
    }
    const pos = data.xpos;
    const qvel = data.qvel;
    const k = this.springStiffness;
    const c = 0.08 * k;
    const p = this.torsoBody * 3;
    let fx = k * (this.springTarget[0] - pos[p]) - c * qvel[this.rootDofAdr];
    let fy = k * (this.springTarget[1] - pos[p + 1]) - c * qvel[this.rootDofAdr + 1];
    let fz = k * (this.springTarget[2] - pos[p + 2]) - c * qvel[this.rootDofAdr + 2];
    const mag = Math.hypot(fx, fy, fz);
    if (!Number.isFinite(mag)) {
      fx = fy = fz = 0;
    } else if (mag > SPRING_TUG_MAX_FORCE) {
      const s = SPRING_TUG_MAX_FORCE / mag;
      fx *= s;
      fy *= s;
      fz *= s;
    }
    xfrc[t] = fx;
    xfrc[t + 1] = fy;
    xfrc[t + 2] = fz;
  }

  private uprightness(): number {
    const { data } = this.requireLive();
    const q = data.xquat;
    const o = this.torsoBody * 4;
    const x = q[o + 1];
    const y = q[o + 2];
    // World-z component of the torso's local z axis.
    return 1 - 2 * (x * x + y * y);
  }

  private observe(): number[] {
    const { data } = this.requireLive();
    const qpos = data.qpos;
    const qvel = data.qvel;
    const r = this.rootQposAdr;
    const d = this.rootDofAdr;
    const obs: number[] = new Array<number>(this.obsDim);
    obs[0] = qpos[r + 2] - this.meta.nominalTorsoZ;
    for (let k = 0; k < 4; k++) obs[1 + k] = qpos[r + 3 + k];
    // Free joint qvel: [0..2] world-frame linear velocity, [3..5] body-frame angular velocity.
    for (let k = 0; k < 6; k++) obs[5 + k] = qvel[d + k];
    const base = 11;
    for (let a = 0; a < this.actDim; a++) {
      obs[base + a] = qpos[this.actQposAdr[a]] - this.actQpos0[a];
      obs[base + this.actDim + a] = qvel[this.actDofAdr[a]] * QVEL_OBS_SCALE;
    }
    for (let i = 0; i < obs.length; i++) obs[i] = clampObs(obs[i]);
    return obs;
  }

  step(
    actions: number[],
    nnTrace?: { hidden1: number[]; hidden2: number[] },
  ): { frame: SimFrame3D; reward: number; done: boolean } {
    const { act, torsoPos, contacts, reward } = this.advance(actions, true);
    const frame = this.buildFrame(torsoPos, contacts, act, nnTrace);
    return { frame, reward, done: !this.alive };
  }

  /**
   * Training fast path: identical physics, reward and fall condition to step(), but skips
   * per-contact force solves and the Float32Array render frame.
   */
  stepHeadless(actions: number[]): { obs: number[]; reward: number; done: boolean; distance: number } {
    const { torsoPos, reward } = this.advance(actions, false);
    return { obs: this.observe(), reward, done: !this.alive, distance: torsoPos[0] - this.startX };
  }

  /** Render frame of the current state without advancing physics (e.g. right after reset()). */
  getCurrentFrame(): SimFrame3D {
    const { model, data } = this.requireLive();
    // Recompute derived quantities (pure: qpos/qvel/warmstart are untouched) in case stepHeadless ran last.
    this.mj.mj_forward(model, data);
    const xpos = data.xpos;
    const tb = this.torsoBody * 3;
    const torsoPos: [number, number, number] = [
      finiteOr(xpos[tb]),
      finiteOr(xpos[tb + 1]),
      finiteOr(xpos[tb + 2]),
    ];
    const ctrl = data.ctrl;
    const act: number[] = new Array<number>(this.actDim);
    for (let a = 0; a < this.actDim; a++) act[a] = finiteOr(ctrl[a]);
    return this.buildFrame(torsoPos, this.collectContacts().list, act);
  }

  private advance(
    actions: number[],
    withContactForces: boolean,
  ): { act: number[]; torsoPos: [number, number, number]; contacts: ContactForce3D[]; reward: number } {
    const { model, data } = this.requireLive();
    const mj = this.mj;

    const act: number[] = new Array<number>(this.actDim);
    let energy = 0;
    const ctrl = data.ctrl;
    for (let a = 0; a < this.actDim; a++) {
      const raw = actions?.[a];
      const v = typeof raw === 'number' && Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
      act[a] = v;
      ctrl[a] = v;
      energy += v * v;
    }

    const x0 = data.xpos[this.torsoBody * 3];
    this.holdParkedBalls();
    for (let s = 0; s < SUBSTEPS; s++) {
      this.applySpringTug();
      mj.mj_step(model, data);
    }
    // mj_step leaves positions-dependent quantities one integration behind; refresh them.
    // The headless path only needs poses + contacts; neither feeds back into the next mj_step.
    if (withContactForces) {
      mj.mj_forward(model, data);
    } else {
      mj.mj_kinematics(model, data);
      mj.mj_collision(model, data);
    }

    const xpos = data.xpos;
    const tb = this.torsoBody * 3;
    const torsoPos: [number, number, number] = [
      finiteOr(xpos[tb]),
      finiteOr(xpos[tb + 1]),
      finiteOr(xpos[tb + 2]),
    ];
    let contacts: ContactForce3D[] = [];
    let torsoTouchesGround: boolean;
    if (withContactForces) {
      const collected = this.collectContacts();
      contacts = collected.list;
      torsoTouchesGround = collected.torsoHit;
    } else {
      torsoTouchesGround = this.torsoTouchesGround();
    }

    const up = finiteOr(this.uprightness(), -1);
    const fwdVel = finiteOr((torsoPos[0] - x0) / CONTROL_DT);
    const wasAlive = this.alive;
    const fell =
      torsoPos[2] < this.limits.minZ || up < this.limits.minUpright || torsoTouchesGround || !Number.isFinite(xpos[tb + 2]);
    if (fell) this.alive = false;

    let reward = 0;
    if (wasAlive) {
      const speedCap = 2 * this.meta.targetSpeed;
      const progress = Math.max(-speedCap, Math.min(speedCap, fwdVel));
      const alive = this.alive ? 0.5 * Math.max(0, up) : 0;
      reward =
        progress + alive - 0.2 * Math.abs(torsoPos[1]) - 0.4 * (1 - up) - (0.01 * energy) / this.actDim;
      reward = finiteOr(reward);
    }
    this.returnScore += reward;
    this.stepCount += 1;
    return { act, torsoPos, contacts, reward };
  }

  /** Same torso-vs-ground/obstacle test as collectContacts(), reading only the geom ids. */
  private torsoTouchesGround(): boolean {
    const { data } = this.requireLive();
    const ncon = data.ncon;
    if (ncon === 0) return false;
    const vec = data.contact;
    try {
      for (let c = 0; c < ncon; c++) {
        const con = vec.get(c);
        if (!con) continue;
        const g1 = con.geom1;
        const g2 = con.geom2;
        con.delete();
        if ((this.isGroundGeom[g1] && this.isTorsoGeom[g2]) || (this.isGroundGeom[g2] && this.isTorsoGeom[g1])) return true;
      }
    } finally {
      vec.delete();
    }
    return false;
  }

  private collectContacts(): { list: ContactForce3D[]; torsoHit: boolean } {
    const { model, data } = this.requireLive();
    const mj = this.mj;
    const list: ContactForce3D[] = [];
    let torsoHit = false;
    const ncon = data.ncon;
    if (ncon === 0 || !this.contactBuf) return { list, torsoHit };
    const vec = data.contact;
    try {
      for (let c = 0; c < ncon; c++) {
        const con = vec.get(c);
        if (!con) continue;
        try {
          const g1 = con.geom1;
          const g2 = con.geom2;
          const ground1 = this.isGroundGeom[g1] === 1;
          const ground2 = this.isGroundGeom[g2] === 1;
          if (ground1 === ground2) continue;
          if ((ground1 && this.isTorsoGeom[g2]) || (ground2 && this.isTorsoGeom[g1])) torsoHit = true;
          if (list.length >= MAX_CONTACTS) continue;
          mj.mj_contactForce(model, data, c, this.contactBuf);
          const f = this.contactBuf.GetView() as Float64Array;
          const fr = con.frame as Float64Array;
          const p = con.pos as Float64Array;
          // Contact-frame force -> world: rows of `frame` are normal, tangent1, tangent2.
          // The force acts on geom2 along +normal; flip when the robot/ball is geom1.
          const sign = ground1 ? 1 : -1;
          const fx = sign * (f[0] * fr[0] + f[1] * fr[3] + f[2] * fr[6]);
          const fy = sign * (f[0] * fr[1] + f[1] * fr[4] + f[2] * fr[7]);
          const fz = sign * (f[0] * fr[2] + f[1] * fr[5] + f[2] * fr[8]);
          const force: [number, number, number] = [finiteOr(fx), finiteOr(fy), finiteOr(fz)];
          list.push({
            pos: [finiteOr(p[0]), finiteOr(p[1]), finiteOr(p[2])],
            force,
            magnitude: Math.hypot(force[0], force[1], force[2]),
            geom1: g1,
            geom2: g2,
          });
        } finally {
          con.delete();
        }
      }
    } finally {
      vec.delete();
    }
    return { list, torsoHit };
  }

  private buildFrame(
    torsoPos: [number, number, number],
    contactForces: ContactForce3D[],
    act: number[],
    nnTrace?: { hidden1: number[]; hidden2: number[] },
  ): SimFrame3D {
    const { data } = this.requireLive();
    const ng = this.ngeom;
    const gx = data.geom_xpos;
    const gm = data.geom_xmat;
    const geomPositions = new Float32Array(ng * 3);
    const geomQuaternions = new Float32Array(ng * 4);
    for (let g = 0; g < ng; g++) {
      geomPositions[g * 3] = finiteOr(gx[g * 3]);
      geomPositions[g * 3 + 1] = finiteOr(gx[g * 3 + 1]);
      geomPositions[g * 3 + 2] = finiteOr(gx[g * 3 + 2]);
      mat2quat(gm, g * 9, geomQuaternions, g * 4);
    }

    const xquat = data.xquat;
    const q = this.torsoBody * 4;
    const qn = Math.hypot(xquat[q], xquat[q + 1], xquat[q + 2], xquat[q + 3]);
    const torsoQuat: [number, number, number, number] =
      qn > 1e-9 && Number.isFinite(qn)
        ? [xquat[q] / qn, xquat[q + 1] / qn, xquat[q + 2] / qn, xquat[q + 3] / qn]
        : [1, 0, 0, 0];

    const qvel = data.qvel;
    const d = this.rootDofAdr;
    const torsoVel: [number, number, number] = [finiteOr(qvel[d]), finiteOr(qvel[d + 1]), finiteOr(qvel[d + 2])];

    const com = data.subtree_com;
    const cb = this.torsoBody * 3;
    const comPos: [number, number, number] = [finiteOr(com[cb]), finiteOr(com[cb + 1]), finiteOr(com[cb + 2])];

    const footPositions = this.footGeoms.map(
      (g) => [finiteOr(gx[g * 3]), finiteOr(gx[g * 3 + 1]), finiteOr(gx[g * 3 + 2])] as [number, number, number],
    );

    const qfrc = data.qfrc_actuator;
    const actuatorTorques = this.actDofAdr.map((dof) => finiteOr(qfrc[dof]));

    const xpos = data.xpos;
    const ballPositions = this.ballBodies.map(
      (b) => [finiteOr(xpos[b * 3]), finiteOr(xpos[b * 3 + 1]), finiteOr(xpos[b * 3 + 2])] as [number, number, number],
    );

    const sanitize = (arr: number[] | undefined): number[] => (arr ? arr.map((v) => finiteOr(v)) : []);

    return {
      time: finiteOr(data.time),
      step: this.stepCount,
      alive: this.alive,
      distance: torsoPos[0] - this.startX,
      returnScore: this.returnScore,
      torsoPos,
      torsoQuat,
      torsoVel,
      comPos,
      geomPositions,
      geomQuaternions,
      contactForces,
      footPositions,
      actuatorTorques,
      observations: this.observe(),
      nnHidden1: sanitize(nnTrace?.hidden1),
      nnHidden2: sanitize(nnTrace?.hidden2),
      nnActions: act,
      ballPositions,
    };
  }

  /**
   * Launches the next dodgeball slot (round-robin over 4 balls) from `origin` toward `target`
   * at `speed` m/s with a slight upward arc to offset gravity drop.
   */
  fireBall(origin: [number, number, number], target: [number, number, number], speed = 13): void {
    const { model, data } = this.requireLive();
    if (![...origin, ...target, speed].every((v) => Number.isFinite(v))) return;
    let dx = target[0] - origin[0];
    let dy = target[1] - origin[1];
    let dz = target[2] - origin[2];
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-6) {
      dx = 1;
      dy = 0;
      dz = 0;
    } else {
      dx /= len;
      dy /= len;
      dz /= len;
    }
    const v = Math.max(0, Math.min(60, speed));
    const i = this.nextBall;
    this.nextBall = (this.nextBall + 1) % BALL_COUNT;
    this.ballActive[i] = true;
    this.setBallCollidable(i, true);

    const qpos = data.qpos;
    const qvel = data.qvel;
    const xfrc = data.xfrc_applied;
    const qa = this.ballQposAdr[i];
    const da = this.ballDofAdr[i];
    qpos[qa] = origin[0];
    qpos[qa + 1] = origin[1];
    qpos[qa + 2] = origin[2];
    qpos[qa + 3] = 1;
    qpos[qa + 4] = 0;
    qpos[qa + 5] = 0;
    qpos[qa + 6] = 0;
    qvel[da] = dx * v;
    qvel[da + 1] = dy * v;
    qvel[da + 2] = dz * v + 1.2;
    qvel[da + 3] = 0;
    qvel[da + 4] = 0;
    qvel[da + 5] = 0;
    const b = this.ballBodies[i] * 6;
    for (let k = 0; k < 6; k++) xfrc[b + k] = 0;
    this.mj.mj_forward(model, data);
  }

  /** Attaches (or with `null` releases) a damped spring between the torso and a world point. */
  setSpringTug(target: [number, number, number] | null, stiffness = 260): void {
    if (target && target.every((v) => Number.isFinite(v))) {
      this.springTarget = [target[0], target[1], target[2]];
      this.springStiffness = Number.isFinite(stiffness) ? Math.max(0, stiffness) : 260;
    } else {
      this.springTarget = null;
      if (this.data) {
        const t = this.torsoBody * 6;
        const xfrc = this.data.xfrc_applied;
        xfrc[t] = 0;
        xfrc[t + 1] = 0;
        xfrc[t + 2] = 0;
      }
    }
  }

  dispose(): void {
    this.contactBuf?.delete();
    this.contactBuf = null;
    this.data?.delete();
    this.data = null;
    this.model?.delete();
    this.model = null;
  }
}
