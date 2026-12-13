import type { MainModule, MjModel } from '@mujoco/mujoco';
import type { GeomRole3D, GeomShape3D, GeomVisualSpec } from '../types/rl3d';

/**
 * Classifies every geom of a compiled MjModel into a render descriptor: primitive shape, size, colour,
 * semantic role (ground / obstacle / torso / limb / foot / ball / sensor, inferred from MJCF names and
 * bodies) and, for actuated limbs, the index of the actuator driving that body.
 */
export function buildGeomSpecs(
  mj: MainModule,
  model: MjModel,
  torsoBody: number,
  jointToActuator: Map<number, number>,
): GeomVisualSpec[] {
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
    else if (body === torsoBody) role = 'torso';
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
