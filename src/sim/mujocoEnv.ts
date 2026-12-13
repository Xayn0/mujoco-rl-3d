import type { DoubleBuffer, MainModule, MjData, MjModel } from '@mujoco/mujoco';
import {
  ROBOT_META_3D,
  type ContactForce3D,
  type GeomVisualSpec,
  type RL3DConfig,
  type RobotMeta3D,
  type SimFrame3D,
} from '../types/rl3d';
import { BALL_COUNT, BALL_MASS, buildRobotMjcfXml } from './mjcfModels';
import { finiteOr, mat2quat } from './frameMath';
import { buildGeomSpecs } from './geomSpecs';
import { collectContacts, torsoTouchesGround } from './contacts';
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

interface FallLimits {
  minZ: number;
  minUpright: number;
}

const FALL_LIMITS: Record<RobotMeta3D['id'], FallLimits> = {
  ant3d: { minZ: 0.18, minUpright: 0.1 },
  quadruped3d: { minZ: 0.2, minUpright: 0.35 },
  humanoid3d: { minZ: 0.62, minUpright: 0.55 },
};

const clampObs = (v: number): number => Math.max(-OBS_CLIP, Math.min(OBS_CLIP, finiteOr(v)));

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
    this.geomSpecs = buildGeomSpecs(mj, model, this.torsoBody, jointToActuator);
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

  private torsoTouchesGround(): boolean {
    return torsoTouchesGround(this.requireLive().data, this.isGroundGeom, this.isTorsoGeom);
  }

  private collectContacts(): { list: ContactForce3D[]; torsoHit: boolean } {
    const { model, data } = this.requireLive();
    if (!this.contactBuf) return { list: [], torsoHit: false };
    return collectContacts(this.mj, model, data, this.contactBuf, this.isGroundGeom, this.isTorsoGeom);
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
